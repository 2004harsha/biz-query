"""PDF/DOCX parsing that keeps page numbers and section headings for citations.

Layout handling is heuristic. Every rule needs positive evidence before it reorders,
relabels or drops anything; when unsure, the text is kept in reading order as is.
"""
from __future__ import annotations

import io
import logging
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import median

import pdfplumber
from docx import Document
from docx.oxml.ns import qn
from pdfminer.pdfdocument import PDFPasswordIncorrect

SUPPORTED = (".pdf", ".docx")

MAX_PDF_PAGES = 1000
MAX_UNZIPPED_BYTES = 200 * 1024 * 1024  # everything in one DOCX, images included
MAX_XML_BYTES = 40 * 1024 * 1024  # its XML alone, which needs about ten times that in memory
MAX_ZIP_ENTRIES = 10_000
MAX_PAGE_EDGES = 3000  # beyond this a page is a drawing, not a ruled table

log = logging.getLogger(__name__)


@dataclass
class Block:
    text: str
    page: int | None  # DOCX has no fixed pages, so this is None there
    section: str


# --- shared text helpers -------------------------------------------------------------

_LEGAL = r"(?:Article|Section|Clause|Appendix|Schedule)\s+[\dA-Z]+[.:]?"
_NUMBERED = re.compile(rf"(?:\d+(?:\.\d+)*[.)]|\d+(?:\.\d+)+|\d+(?=\s+[A-Z])|{_LEGAL})\s+\S")
_DEEP_NUMBER = re.compile(rf"(?:\d+(?:\.\d+)+\.?|{_LEGAL})\s+[A-Z]")
_TOP_NUMBER = re.compile(r"\d+\.?\s+[A-Z]")
_PERIOD = re.compile(r"(?:(?:FY|Q[1-4]|H[12])\W*)?(?:(?:19|20)?\d\d)?[AEF]?", re.I)  # 2024, FY24, Q3 2024
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*\s+(?=[A-Z0-9\"'(])")
# First halves that usually keep their hyphen when a line breaks there.
_COMPOUND = set("""all anti best co cross cost day double end ex fixed full half high in inter large
long low medium mid multi near non off on one part post pre pro real risk self semi short single
small sub term third time top two up user well year zero""".split())


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+(?:-[a-z]+)*", text.lower()))


def _join(left: str, right: str, vocab: set[str] = frozenset()) -> str:
    """Join two lines, undoing end-of-line hyphenation."""
    if not left or not right:
        return left or right
    if left.endswith("\u00ad"):
        return left[:-1] + right
    if re.search(r"\w[-\u2010]$", left):
        first = re.search(r"([^\W\d_]+)[-\u2010]$", left)
        second = re.match(r"[^\W\d_]+", right)
        if first and second and second[0][0].islower() and first[1][-1].islower():
            a, b = first[1].lower(), second[0].lower()
            chained = left[:first.start()].endswith(("-", "\u2010"))  # state-of-the-|art
            if a + b in vocab or not (f"{a}-{b}" in vocab or a in _COMPOUND or chained):
                return left[:-1] + right
        return left + right
    return f"{left} {right}"


def _is_label(text: str) -> bool:
    """Short text without closing punctuation: what a heading looks like."""
    return (len(text) <= 100 and len(text.split()) <= 12 and text[-1] not in ".,;:!?|"
            and (text[0].isupper() or text[0].isdigit()) and any(c.isalpha() for c in text))


def _is_numbered_heading(text: str, following: str) -> bool:
    """'4.2 Termination' above a paragraph, but not list items or contents lines."""
    if not _is_label(text) or text[-1].isdigit() or _NUMBERED.match(following):
        return False
    if _DEEP_NUMBER.match(text):
        return len(following) > 20
    return bool(_TOP_NUMBER.match(text)) and len(text.split()) <= 7 and len(following) > max(40, len(text))


def _find_header(rows: list[list[str | None]], bold: bool) -> list[str] | None:
    """The first row if it labels the columns. None marks a merged cell."""
    head, body = rows[0], rows[1:]
    if (not body or len(head) < 2 or not all(head[1:]) or head[0] is None
            or len(set(head)) < len(head) or max(map(len, head)) > 60):
        return None
    if bold:
        return head
    if any(re.search(r"\d", h) and not _PERIOD.fullmatch(h) for h in head):
        return None
    if sum((r[0] or "").endswith(":") for r in rows) > len(rows) / 2:
        return None  # "Label: | value" form
    # Without bold, the evidence is a column of figures under a label.
    for i in range(1, len(head)):
        cells = [r[i] for r in body if r[i]]
        if cells and all(re.search(r"\d", c) for c in cells) and not all(_PERIOD.fullmatch(c) for c in cells):
            return head
    return None


def _render_rows(rows: list[list[str | None]], header: list[str] | None) -> list[str]:
    out = []
    for row in rows:
        if header and row == header:
            continue
        if header and len(row) == len(header):
            cells = [f"{h.rstrip(' :')}: {c}" if h else c for h, c in zip(header, row) if c]
        else:
            cells = [c for c in row if c]
        if cells:
            out.append(" | ".join(cells) + ".")
    return out


def _table_text(rows: list[list[str | None]], bold: bool) -> tuple[list[str], list[str] | None]:
    """Rendered rows plus the header they were labelled with."""
    title = []
    if len(rows) > 2 and len(rows[0]) > 1 and rows[0][0] and not any(rows[0][1:]):
        title, rows = [rows[0][0].rstrip(".") + "."], rows[1:]  # caption merged across the top
    header = _find_header(rows, bold)
    return title + _render_rows(rows, header), header


class _Builder:
    """Collects blocks. Headings that follow each other directly form one section path."""

    def __init__(self):
        self.blocks: list[Block] = []
        self.section = ""
        self._open: list[str] = []  # headings still waiting for body text
        self._page = None

    def heading(self, text: str, page: int | None) -> None:
        text = " ".join(text.split())
        if len(" > ".join(self._open + [text])) > 200:
            self._settle()  # a long run of headings is content, not a path
        self._open.append(text)
        self._page = page
        self.section = " > ".join(self._open)

    def add(self, text: str, page: int | None) -> Block:
        self._open = []
        self.blocks.append(Block(" ".join(text.split()), page, self.section))
        return self.blocks[-1]

    def _settle(self) -> None:
        if self._open:
            self.add(self.section, self._page)

    def finish(self) -> list[Block]:
        self._settle()
        return self.blocks


# --- PDF -----------------------------------------------------------------------------

@dataclass
class _Seg:
    """A run of text with no wide gap in it."""
    x0: float
    x1: float
    text: str
    size: float
    bold: bool


@dataclass
class _Item:
    """One visual line, or one table when rows is set."""
    top: float
    bottom: float
    segs: list[_Seg]
    text: str
    rows: list[str] | None = None  # rendered table rows
    cells: list[list[str | None]] | None = None  # raw table cells
    head_bold: bool = False
    header: list[str] | None = None

    @property
    def x0(self) -> float:
        return self.segs[0].x0

    @property
    def x1(self) -> float:
        return self.segs[-1].x1

    @property
    def size(self) -> float:
        return max(self.segs, key=lambda s: len(s.text)).size

    @property
    def bold(self) -> bool:
        return all(s.bold for s in self.segs)


def _is_bold(fontname: str | None) -> bool:
    return bool(re.search(r"bold|black|heavy|demi", fontname or "", re.I))


def _segments(chars: list[dict], text: str = "") -> list[_Seg]:
    """Split one line of characters wherever there is a column-sized gap.

    pdfplumber leaves spaces out of a line's characters, so they are recovered from its text.
    """
    groups, space, at = [], False, 0
    for c in chars:
        if at < len(text):
            space = space or text[at] == " "
            at += (text[at] == " ") + len(unicodedata.normalize("NFKC", c["text"]))  # ligatures are expanded
        if c["text"].isspace():
            space = True
            continue
        gap = c["x0"] - groups[-1][-1][0]["x1"] if groups else 0
        if not groups or gap >= max(8, 0.9 * c["size"]):
            groups.append([(c, "")])
        else:
            groups[-1].append((c, " " if space or gap > 3 else ""))
        space = False
    segs = []
    for group in groups:
        size = Counter(round(c["size"], 1) for c, _ in group).most_common(1)[0][0]
        segs.append(_Seg(group[0][0]["x0"], max(c["x1"] for c, _ in group),
                         "".join(gap + c["text"] for c, gap in group), size,
                         all(map(_is_bold, {c.get("fontname") for c, _ in group}))))
    return segs


def _cell_text(chars: list[dict]) -> str:
    lines: list[list[dict]] = []
    for c in sorted(chars, key=lambda c: c["top"]):
        if lines and c["top"] - lines[-1][-1]["top"] <= 3:
            lines[-1].append(c)
        else:
            lines.append([c])
    text = ""
    for line in lines:
        text = _join(text, " ".join(s.text for s in _segments(sorted(line, key=lambda c: c["x0"]))))
    return text


def _ruled_tables(page) -> tuple[list[_Item], set[int]]:
    """Tables drawn with lines, and the ids of the characters inside them."""
    if not (page.lines or page.rects or page.curves) or len(page.edges) > MAX_PAGE_EDGES:
        return [], set()
    found, used = [], set()
    for table in page.find_tables():
        grid = [row.cells for row in table.rows]
        if len(grid) < 2 or max(map(len, grid)) < 2:
            continue
        cells = [(r, c, box) for r, row in enumerate(grid) for c, box in enumerate(row) if box]
        content, last = defaultdict(list), None
        x0, top, x1, bottom = table.bbox

        def inside(cell, x, y):
            return cell[2][0] <= x <= cell[2][2] and cell[2][1] <= y <= cell[2][3]

        for char in page.chars:
            x, y = (char["x0"] + char["x1"]) / 2, (char["top"] + char["bottom"]) / 2
            if not (x0 <= x <= x1 and top <= y <= bottom) or id(char) in used:
                continue
            if not (last and inside(last, x, y)):
                last = next((cell for cell in cells if inside(cell, x, y)), None)
            if last:
                content[last[:2]].append(char)
        rows = [[_cell_text(content[r, c]) if box else None for c, box in enumerate(row)]
                for r, row in enumerate(grid)]
        columns = [c for c in range(len(rows[0])) if any(row[c] for row in rows)]
        numbers = [r for r, row in enumerate(rows) if any(row)]
        rows = [[rows[r][c] for c in columns] for r in numbers]
        filled = sum(bool(c) for row in rows for c in row)
        # Page frames, charts and layout boxes also look like grids: leave their text alone.
        if (len(rows) < 2 or len(columns) < 2 or filled < 0.5 * len(rows) * len(columns)
                or max(len(c or "") for row in rows for c in row) > 600):
            continue

        def bold(r):
            return all(_is_bold(ch.get("fontname")) for c in columns for ch in content[r, c]
                       if not ch["text"].isspace())

        start = 1 if len(rows) > 2 and not any(rows[0][1:]) else 0
        found.append(_Item(top, bottom, [_Seg(x0, x1, "", 0, False)], "", rows=[], cells=rows,
                           head_bold=bold(numbers[start]) and not bold(numbers[start + 1])))
        used.update(id(ch) for chars in content.values() for ch in chars)
    return found, used


def _read_page(page) -> list[_Item]:
    tables, used = _ruled_tables(page)
    if used:
        page = page.filter(lambda obj: id(obj) not in used)
    items = []
    for line in page.extract_text_lines(return_chars=True):
        text, segs = line["text"].strip(), _segments(line["chars"], line["text"])
        if text and segs:
            items.append(_Item(line["top"], line["bottom"], segs, text))
    if tables:
        items = sorted(items + tables, key=lambda i: i.top)
    return items


def _drop_running_lines(pages: list[tuple[list[_Item], float]]) -> None:
    """Remove headers, footers and page numbers that recur in the page margins."""
    groups = defaultdict(list)
    for number, (items, height) in enumerate(pages):
        zone = max(60, 0.085 * height)
        for item in items:
            if item.rows is None and (item.top < zone or item.bottom > height - zone):
                numbers = [int(n) for n in re.findall(r"\d{1,9}", item.text)]
                key = re.sub(r"\d{1,9}", "#", item.text), item.top < height / 2
                groups[key].append((number, item, numbers))
    drop = set()
    for (text, _), group in groups.items():
        middle = median(g[1].top for g in group)
        near = [g for g in group if abs(g[1].top - middle) <= 3]
        # Each number must stay the same or count up with the pages; otherwise it is data.
        for i in range(text.count("#")):
            if not near or i >= len(near[0][2]):
                break
            fixed, fixed_n = Counter(g[2][i] for g in near).most_common(1)[0]
            step, step_n = Counter(g[2][i] - g[0] for g in near).most_common(1)[0]
            near = [g for g in near if (g[2][i] == fixed if fixed_n >= step_n else g[2][i] - g[0] == step)]
        count = len({g[0] for g in near})
        if count >= 3 or (count == 2 and len(pages) <= 4):
            drop.update(id(g[1]) for g in near)
        if re.fullmatch(r"page #(?: (?:of|/) #)?", text, re.I):
            drop.update(id(g[1]) for g in group)
    for items, _ in pages:
        items[:] = [i for i in items if id(i) not in drop]


def _render_tables(pages: list[tuple[list[_Item], float]]) -> None:
    """Turn ruled tables into text, carrying the header over when one spans pages."""
    previous = None  # a labelled table that ended the page before
    for items, _ in pages:
        for position, item in enumerate(items):
            if item.cells is None:
                continue
            if (position == 0 and previous and not item.head_bold and len(item.cells[0]) == len(previous.header)
                    and abs(previous.x0 - item.x0) < 3 and abs(previous.x1 - item.x1) < 3):
                item.header = previous.header
                item.rows = _render_rows(item.cells, item.header)
            else:
                item.rows, item.header = _table_text(item.cells, item.head_bold)
        previous = items[-1] if items and items[-1].header else None


def _aligned_tables(items: list[_Item]) -> list[_Item]:
    """Label rows of tables drawn without lines: cells must sit under a header, with figures."""
    out, i = [], 0
    while i < len(items):
        head, j = items[i], i + 1
        if head.rows is None and len(head.segs) > 1:
            while (j < len(items) and items[j].rows is None and len(items[j].segs) == len(head.segs)
                   and items[j].top - items[j - 1].bottom < 2 * head.size
                   and all(min(a.x1, b.x1) > max(a.x0, b.x0) for a, b in zip(head.segs, items[j].segs))):
                j += 1
        rows = [[s.text for s in item.segs] for item in items[i:j]]
        header = _find_header(rows, False) if len(rows) >= 3 else None
        if header:
            box = _Seg(min(k.x0 for k in items[i:j]), max(k.x1 for k in items[i:j]), "", 0, False)
            out.append(_Item(head.top, items[j - 1].bottom, [box], "", rows=_render_rows(rows, header)))
            i = j
        else:
            out.append(head)
            i += 1
    return out


def _is_prose(side: list[_Item], total: float) -> bool:
    """True for a column of running text; False for table cells, labels and figures."""
    lines = [i for i in side if i.rows is None]
    if len(lines) < 3:
        return False
    text = "".join(i.text for i in lines)
    width = max(i.x1 for i in lines) - min(i.x0 for i in lines)
    pitch = median(b.top - a.top for a, b in zip(lines, lines[1:]))
    return (width >= 0.22 * total and median(i.x1 - i.x0 for i in lines) >= 0.55 * width
            and median(len(i.text.split()) for i in lines) >= 4
            and sum(c.isdigit() for c in text) < 0.2 * len(text)
            and pitch < 2.2 * median(i.size for i in lines))


def _order_band(band: list[_Item], edge: float, total: float) -> list[_Item] | None:
    """Left column then right column, or None unless both sides are running text."""
    sides: tuple[list, list] = [], []
    for item in band:
        for side, segs in zip(sides, ([s for s in item.segs if s.x0 < edge],
                                      [s for s in item.segs if s.x0 >= edge])):
            if len(segs) == len(item.segs):
                side.append(item)
            elif segs:
                side.append(_Item(item.top, item.bottom, segs, " ".join(s.text for s in segs)))
    ordered = [_split_columns(s) or (s if _is_prose(s, total) else None) for s in sides]
    return ordered[0] + ordered[1] if all(ordered) else None


def _split_columns(items: list[_Item]) -> list[_Item] | None:
    """Items in column order, or None if the page is not clearly set in columns."""
    if len(items) < 3:
        return None
    left, right = min(i.x0 for i in items), max(i.x1 for i in items)
    total = right - left
    starts = Counter(round(s.x0) for i in items for s in i.segs
                     if left + 0.25 * total < s.x0 < left + 0.75 * total)
    for start, count in starts.most_common(4):
        if count < 3:
            break
        edge, out, band, changed = start - 1, [], [], False
        for item in items + [None]:
            if item and not any(s.x0 < edge < s.x1 for s in item.segs):
                band.append(item)
                continue
            # A line across both columns, such as a title, ends the band above it.
            ordered = _order_band(band, edge, total)
            changed = changed or ordered is not None
            out += ordered or band
            band = []
            if item:
                out.append(item)
        if changed:
            return out
    return None


def _merge_large_lines(items: list[_Item], body: float) -> list[tuple[_Item, bool]]:
    """Pair each item with 'is a large heading', joining headings that wrap."""
    out, i = [], 0
    while i < len(items):
        item, j = items[i], i + 1
        if item.rows is not None or item.size <= body * 1.1:
            out.append((item, False))
            i += 1
            continue
        while (j < len(items) and items[j].rows is None and items[j].size == item.size
               and 0 <= items[j].top - items[j - 1].top < 1.5 * item.size):
            j += 1
        text = ""
        for line in items[i:j]:
            text = _join(text, line.text)
        if len(text) < 160 and j - i <= 3:
            out.append((_Item(item.top, items[j - 1].bottom, item.segs, text), True))
        else:  # a paragraph that happens to be set in larger type
            out.extend((line, False) for line in items[i:j])
        i = j
    return out


def _join_across_pages(blocks: list[Block], prose: dict[int, bool], vocab: set[str]) -> list[Block]:
    """Move the end of a sentence that runs onto the next page back to where it starts."""
    out: list[Block] = []
    for block in blocks:
        prev = out[-1] if out else None
        if (prev and id(prev) in prose and id(block) in prose and block.page == prev.page + 1
                and block.section == prev.section and not re.search(r"[.!?:;][\"')\]]*$", prev.text)
                and (block.text[0].islower() or (prose[id(prev)] and block.text[0].isalnum()
                                                 and not _NUMBERED.match(block.text)))):
            end = _SENTENCE_END.search(block.text)
            tail, rest = (block.text[:end.end()].strip(), block.text[end.end():]) if end else (block.text, "")
            if len(tail) <= 600:
                prev.text = _join(prev.text, tail, vocab)
                if not rest:
                    continue
                block.text = rest
        out.append(block)
    return out


class _TooLarge(ValueError):
    pass


def _read_pages(data: bytes) -> list[tuple[list[_Item], float]]:
    damaged = "This PDF could not be read. The file appears to be damaged."
    pages, failed = [], 0
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            if len(pdf.pages) > MAX_PDF_PAGES:
                raise _TooLarge(f"This PDF has more than {MAX_PDF_PAGES:,} pages. Split it into smaller files.")
            for page in pdf.pages:
                try:
                    pages.append((_read_page(page), float(page.height)))
                except Exception:
                    log.warning("Skipped unreadable PDF page %s", page.page_number, exc_info=True)
                    pages.append(([], 1.0))  # keeps later page numbers right
                    failed += 1
                page.close()
    except _TooLarge:
        raise
    except Exception as error:
        if any(isinstance(e, PDFPasswordIncorrect) for e in (error, *error.args)):
            raise ValueError("This PDF is password-protected. Remove the password and upload it again.") from error
        raise ValueError(damaged) from error
    if failed == len(pages):
        raise ValueError(damaged)
    return pages


def _parse_pdf(data: bytes) -> list[Block]:
    pages = _read_pages(data)
    _drop_running_lines(pages)
    _render_tables(pages)
    # The size covering the most characters is body text; larger short lines are headings.
    weight, heavy, vocab = Counter(), Counter(), set()
    for items, _ in pages:
        for item in items:
            weight[item.size] += len(item.text)
            heavy[item.size] += len(item.text) * item.bold
            vocab |= _words(re.sub(r"\S+[-\u2010]$", "", item.text))
    body = weight.most_common(1)[0][0] if weight else 0
    bold_is_rare = heavy[body] < 0.3 * weight[body]

    def is_guessed_heading(item, prev, following) -> bool:
        """A body-size line that is bold or numbered, and stands apart from its neighbours."""
        if not following or following.rows is not None or not _is_label(item.text) or following.text[0].islower():
            return False
        gap = item.top - prev.bottom if prev else 0
        if prev and 0 <= gap <= 0.6 * item.size and prev.text[-1] not in ".!?:":
            return False
        return ((item.bold and bold_is_rare and not following.bold and item.size >= body)
                or (len(item.segs) == 1 and _is_numbered_heading(item.text, following.text)))

    build = _Builder()
    prose: dict[int, bool] = {}  # id of each paragraph block -> its last line was full width
    for number, (items, _) in enumerate(pages, 1):
        items = _aligned_tables(items)
        lines = _merge_large_lines(_split_columns(items) or items, body)
        widest = max((i.x1 - i.x0 for i in items), default=0)
        text, full, prev = "", False, None

        def flush():
            nonlocal text
            if text:
                prose[id(build.add(text, number))] = full
                text = ""

        for index, (item, large) in enumerate(lines):
            following = lines[index + 1][0] if index + 1 < len(lines) else None
            if item.rows is not None:
                flush()
                for row in item.rows:
                    build.add(row, number)
                prev = None
                continue
            if large or is_guessed_heading(item, prev, following):
                flush()
                build.heading(item.text, number)
            else:
                text = _join(text, item.text, vocab)
                full = item.x1 - item.x0 > 0.8 * widest
            prev = item
        flush()
    return _join_across_pages(build.finish(), prose, vocab)


# --- DOCX ----------------------------------------------------------------------------

_P, _TBL, _TR, _TC, _T = (qn(f"w:{t}") for t in ("p", "tbl", "tr", "tc", "t"))
_VAL, _PPR, _PSTYLE, _OUTLINE = (qn(f"w:{t}") for t in ("val", "pPr", "pStyle", "outlineLvl"))
_TEXTBOX = qn("w:txbxContent")
_WRAPPERS = {qn(f"w:{t}") for t in ("sdt", "sdtContent", "customXml", "ins", "moveTo", "smartTag")}
_HIDDEN = {qn("w:del"), qn("w:moveFrom"), _PPR, qn("w:rPr"),
           "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"}
_GLYPHS = {qn("w:tab"): "\t", qn("w:ptab"): "\t", qn("w:br"): "\n", qn("w:cr"): "\n",
           qn("w:noBreakHyphen"): "-"}
_LEVELS = set("012345678")  # outline levels of headings; 9 means body text


def _children(element):
    """Child elements, looking through content controls and tracked insertions."""
    for child in element.iterchildren():
        if child.tag in _WRAPPERS:
            yield from _children(child)
        else:
            yield child


def _para_text(element) -> tuple[str, list]:
    """Visible text of a paragraph, and any text boxes anchored in it."""
    parts, boxes = [], []

    def visit(node):
        for child in node.iterchildren():
            if child.tag == _T:
                parts.append(child.text or "")
            elif child.tag in _GLYPHS:
                parts.append(_GLYPHS[child.tag])
            elif child.tag == _TEXTBOX:
                boxes.append(child)
            elif child.tag not in _HIDDEN:
                visit(child)

    visit(element)
    return "".join(parts).strip(), boxes


def _para_bold(element) -> bool:
    runs = [r for r in element.iter(qn("w:r")) if any((t.text or "").strip() for t in r.iter(_T))]
    marks = [r.find(f"{qn('w:rPr')}/{qn('w:b')}") for r in runs]
    return bool(runs) and all(m is not None and m.get(_VAL) not in ("0", "false", "off") for m in marks)


def _number(element, default: int) -> int:
    value = element.get(_VAL, "") if element is not None else ""
    return max(default, min(int(value), 64)) if value.isdecimal() else default


class _DocxReader:
    def __init__(self, doc):
        self.build = _Builder()
        self.styles = {s.style_id: self._style_kind(s) for s in doc.styles}

    @staticmethod
    def _style_kind(style) -> str:
        """'heading', 'toc' or '', following the styles this one is based on."""
        seen = set()
        while style is not None and style.style_id not in seen:
            seen.add(style.style_id)
            name = (style.name or "").lower()
            level = style.element.find(f"{_PPR}/{_OUTLINE}")
            if name.startswith("toc"):
                return "toc"
            if name.startswith("heading") or name == "title" or (level is not None and level.get(_VAL) in _LEVELS):
                return "heading"
            style = getattr(style, "base_style", None)
        return ""

    def kind(self, para) -> str:
        props = para.find(_PPR)
        if props is None:
            return ""
        level, style = props.find(_OUTLINE), props.find(_PSTYLE)
        if level is not None and level.get(_VAL) in _LEVELS:
            return "heading"
        return self.styles.get(style.get(_VAL), "") if style is not None else ""

    def walk(self, container, guess: bool = True) -> None:
        """Read paragraphs and tables in order. guess allows headings without a heading style."""
        nodes = [(c, *(_para_text(c) if c.tag == _P else ("", [])))
                 for c in _children(container) if c.tag in (_P, _TBL)]
        nodes = [n for n in nodes if n[0].tag == _TBL or n[1] or n[2]]
        for i, (node, text, boxes) in enumerate(nodes):
            if node.tag == _TBL:
                self.table(node)
                continue
            kind = self.kind(node)
            if text and kind == "heading":
                self.build.heading(text, None)
            elif text and kind != "toc":
                after, below, _ = nodes[i + 1] if i + 1 < len(nodes) else (None, "", None)
                if guess and below and not re.search(r"[\n\t]", text) and _is_label(text) and (
                        _is_numbered_heading(text, below)
                        or (_para_bold(node) and not _para_bold(after) and len(below) > len(text))):
                    self.build.heading(text, None)
                else:
                    self.build.add(text, None)
            for box in boxes:
                self.walk(box, guess=False)

    @staticmethod
    def _grid(table) -> list[list]:
        """Cell elements by row and column; None continues a horizontal merge."""
        grid: list[list] = []
        for tr in (c for c in _children(table) if c.tag == _TR):
            row = [None] * _number(tr.find(f"{qn('w:trPr')}/{qn('w:gridBefore')}"), 0)
            for tc in (c for c in _children(tr) if c.tag == _TC):
                span = tc.find(f"{qn('w:tcPr')}/{qn('w:gridSpan')}")
                merge = tc.find(f"{qn('w:tcPr')}/{qn('w:vMerge')}")
                if (merge is not None and merge.get(_VAL, "continue") == "continue"
                        and grid and len(row) < len(grid[-1])):
                    tc = grid[-1][len(row)]  # merged downwards: repeat the value on every row
                row += [tc] + [None] * (_number(span, 1) - 1)
            if any(c is not None for c in row):
                grid.append(row)
        return grid

    def table(self, table) -> None:
        grid = self._grid(table)
        if not grid:
            return
        styled = [[c is not None and any(self.kind(p) == "heading" for p in c.iter(_P)) for c in row] for row in grid]
        # Heading styles across the first row only are column labels.
        labels = (len(grid) > 1 and not any(map(any, styled[1:]))
                  and all(s or c is None for s, c in zip(styled[0], grid[0])))
        nested = next(table.iterdescendants(_TBL), None) is not None
        if nested or max(map(len, grid)) == 1 or (any(map(any, styled)) and not labels):
            # The table is page layout, not data: read each cell as its own small document.
            for cell in dict.fromkeys(c for row in grid for c in row if c is not None):
                self.walk(cell, guess=False)
            return
        width = max(map(len, grid))
        filled = [(row, texts) for row in grid
                  if any(texts := [None if c is None else self.cell(c) for c in row] + [""] * (width - len(row)))]
        if not filled:
            return
        rows = [texts for _, texts in filled]
        start = 1 if len(rows) > 2 and not any(rows[0][1:]) else 0
        first = filled[start][0]
        flagged = any(c is not None and c.getparent().find(f"{qn('w:trPr')}/{qn('w:tblHeader')}") is not None
                      for c in first)
        strong = labels or flagged or (len(rows) > start + 1 and self.row_bold(first)
                                       and not self.row_bold(filled[start + 1][0]))
        for line in _table_text(rows, strong)[0]:
            self.build.add(line, None)

    @staticmethod
    def cell(cell) -> str:
        parts = []
        for para in (c for c in _children(cell) if c.tag == _P):
            text, boxes = _para_text(para)
            parts += [text] + [_para_text(p)[0] for box in boxes for p in box.iter(_P)]
        return " ".join(" ".join(parts).split())

    @staticmethod
    def row_bold(row) -> bool:
        paras = [p for c in row if c is not None for p in c.iter(_P) if _para_text(p)[0]]
        return bool(paras) and all(map(_para_bold, paras))


def _check_archive(data: bytes) -> None:
    """Reject files that are not DOCX, and ones that unpack to an unreasonable size."""
    if data.startswith(b"\xd0\xcf\x11\xe0"):
        if "EncryptedPackage".encode("utf-16-le") in data:
            raise ValueError("This Word file is password-protected. Remove the password and upload it again.")
        raise ValueError("This is an older Word format (.doc). Save it as .docx and upload it again.")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
    except Exception as error:
        raise ValueError("This DOCX could not be read. The file appears to be damaged.") from error
    # zipfile never reads past the declared size, so these totals can be trusted.
    xml = sum(e.file_size for e in entries if e.filename.lower().endswith((".xml", ".rels")))
    if (len(entries) > MAX_ZIP_ENTRIES or xml > MAX_XML_BYTES
            or sum(e.file_size for e in entries) > MAX_UNZIPPED_BYTES):
        raise ValueError("This DOCX is too large to process once unpacked. Split it into smaller files.")


def _parse_docx(data: bytes) -> list[Block]:
    _check_archive(data)
    try:
        doc = Document(io.BytesIO(data))
        reader = _DocxReader(doc)
        reader.walk(doc.element.body)
        return reader.build.finish()
    except Exception as error:
        raise ValueError("This DOCX could not be read. It may be damaged or not a Word document.") from error


def parse_document(name: str, data: bytes) -> list[Block]:
    """Parse a file into blocks. Returns [] when it has no text, such as a scanned PDF."""
    lower = name.lower()
    if not lower.endswith(SUPPORTED):
        raise ValueError("Unsupported file format. Please upload a PDF or DOCX file.")
    if not data:
        raise ValueError("This file is empty.")
    return _parse_pdf(data) if lower.endswith(".pdf") else _parse_docx(data)

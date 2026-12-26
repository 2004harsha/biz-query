"""Real-world layout problems in PDF and DOCX files, built in code."""
import io
import time
import zipfile

import docx
import pytest
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph, SimpleDocTemplate, Table,
                                TableStyle)

from src import document_processor as dp
from src.document_processor import parse_document

STYLES = getSampleStyleSheet()
FILLER = "Managers explain these arrangements to their teams and keep written records for later review. "


def draw(*pages, encrypt=None):
    """Each page is a list of (x, y from top, text[, font, size])."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter, encrypt=encrypt)
    for page in pages:
        for x, y, text, *font in page:
            c.setFont(*(font or ("Helvetica", 10)))
            c.drawString(x, 792 - y, text)
        c.showPage()
    c.save()
    return buf.getvalue()


def flow(*parts, **options):
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=letter, **options).build(list(parts))
    return buf.getvalue()


def save(doc):
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def text_of(blocks):
    return " ".join(b.text for b in blocks)


def lines(*texts, x=72, y=90, step=13):
    return [(x, y + i * step, t) for i, t in enumerate(texts)]


def fill_table(table, rows):
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            table.cell(r, c).text = value


# --- PDF ---

def test_running_headers_and_page_numbers_are_dropped():
    pages = [[(72, 40, "Acme Ltd - Confidential"), *lines(f"Topic {n} is described here for all readers.", FILLER),
              (280, 760, f"Page {n} of 4")] for n in range(1, 5)]
    blocks = parse_document("a.pdf", draw(*pages))
    text = text_of(blocks)
    assert "Confidential" not in text and "Page" not in text
    assert [b.page for b in blocks] == [1, 2, 3, 4] and "Topic 3 is described" in blocks[2].text


def test_margin_text_that_is_data_is_kept():
    pages = [[*lines(FILLER), (72, 750, f"Total due: ${amount}")] for amount in (410, 975, 120)]
    text = text_of(parse_document("a.pdf", draw(*pages)))
    assert all(f"${n}" in text for n in (410, 975, 120))


@pytest.mark.parametrize("offset", [0, 6])
def test_two_columns_read_left_then_right(offset):
    left = ["The supplier shall deliver all goods to", "the warehouse named in the order and",
            "bears the risk of loss until delivery.", "Late delivery entitles the buyer to a",
            "credit of five percent per full week."]
    right = ["Payment is due forty days after receipt", "of a correct invoice sent by email to",
             "the finance team of the buyer. Interest", "accrues on late amounts at the rate of",
             "two percent above the base rate."]
    title = (72, 60, "Supply terms agreed between the buyer and the supplier for the current year", "Helvetica", 14)
    page = [title, *lines(*left, y=100), *lines(*right, x=330, y=100 + offset)]
    blocks = parse_document("a.pdf", draw(page))
    assert text_of(blocks) == " ".join(left + right)
    assert blocks[0].section.startswith("Supply terms")


def test_platypus_two_column_document():
    buf = io.BytesIO()
    doc = BaseDocTemplate(buf, pagesize=letter)
    doc.addPageTemplates(PageTemplate(frames=[Frame(60, 60, 235, 670), Frame(315, 60, 235, 670)]))
    sentences = [f"Rule number {i} covers the handling of equipment that is issued to field staff." for i in range(75)]
    doc.build([Paragraph(" ".join(sentences[i:i + 5]), STYLES["BodyText"]) for i in range(0, 75, 5)])
    text = text_of(parse_document("a.pdf", buf.getvalue()))
    assert text == " ".join(sentences)


def test_label_value_layout_is_not_treated_as_columns():
    rows = [("Supplier", "Northwind Traders"), ("Contact", "Maria Lopez"), ("City", "Leeds"),
            ("Currency", "Pounds sterling"), ("Status", "Approved supplier")]
    page = [p for i, (a, b) in enumerate(rows) for p in ((72, 100 + 14 * i, a), (330, 100 + 14 * i, b))]
    assert "Contact Maria Lopez City Leeds" in text_of(parse_document("a.pdf", draw(page)))


def test_ruled_table_rows_carry_headers():
    table = Table([["Region", "Revenue"], ["EMEA", "$4M"], ["APAC", "$7M"]],
                  style=TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))
    data = flow(Paragraph("Revenue by region is shown below.", STYLES["BodyText"]), table,
                Paragraph("Figures are unaudited.", STYLES["BodyText"]))
    assert [b.text for b in parse_document("a.pdf", data)] == [
        "Revenue by region is shown below.", "Region: EMEA | Revenue: $4M.", "Region: APAC | Revenue: $7M.",
        "Figures are unaudited."]


def test_table_across_pages_keeps_header():
    rows = [["Site", "Owner"]] + [[f"Site {i}", f"Owner {i}"] for i in range(60)]
    table = Table(rows, style=TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                                          ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]))
    blocks = parse_document("a.pdf", flow(table))
    assert blocks[-1].text == "Site: Site 59 | Owner: Owner 59." and blocks[-1].page == 2 and len(blocks) == 60


def test_table_without_rules():
    rows = [("Region", "2023", "2024"), ("EMEA", "$4M", "$5M"), ("APAC", "$7M", "$9M")]
    page = lines(FILLER) + [(x, 130 + 14 * i, v) for i, r in enumerate(rows) for x, v in zip((72, 200, 300), r)]
    assert "Region: APAC | 2023: $7M | 2024: $9M." in text_of(parse_document("a.pdf", draw(page)))


def test_ambiguous_table_keeps_plain_cells():
    table = Table([["Supplier", "Northwind"], ["City", "Leeds"], ["Status", "Approved"]],
                  style=TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))
    assert [b.text for b in parse_document("a.pdf", flow(table))] == [
        "Supplier | Northwind.", "City | Leeds.", "Status | Approved."]


def test_hyphenated_line_breaks():
    page = lines("Either party may request termi-", "nation of a long-", "term lease, and cost-", "effective options",
                 "remain cost-effective.")
    assert text_of(parse_document("a.pdf", draw(page))) == (
        "Either party may request termination of a long-term lease, and cost-effective options remain cost-effective.")


def test_bold_and_numbered_headings_at_body_size():
    page = [(72, 90, "Notice period", "Helvetica-Bold", 10), *lines(FILLER, "It is thirty days.", y=104),
            (72, 150, "4.2 Governing law"), *lines(FILLER, "English law applies.", y=170)]
    blocks = parse_document("a.pdf", draw(page))
    assert [b.section for b in blocks] == ["Notice period", "4.2 Governing law"]


def test_bold_words_and_lists_inside_text_are_not_headings():
    page = [*lines("The buyer must send every notice to"), (72, 103, "Northwind Traders", "Helvetica-Bold", 10),
            *lines("Registered Office in Leeds.", "1. Sign the form", "2. Send the form to the finance team in Leeds",
                   FILLER, y=116)]
    blocks = parse_document("a.pdf", draw(page))
    assert {b.section for b in blocks} == {""} and "notice to Northwind Traders Registered" in blocks[0].text


def test_heading_paths_wrapping_and_trailing_headings():
    big = ("Helvetica-Bold", 16)
    page = [(72, 90, "Master Agreement", "Helvetica-Bold", 22), (72, 130, "Termination for convenience and", *big),
            (72, 149, "continuity of service", *big), *lines(FILLER, FILLER, y=180),
            (72, 230, "Fees", *big), *lines(FILLER, y=255), (72, 300, "Signatures", *big)]
    blocks = parse_document("a.pdf", draw(page))
    assert [b.section for b in blocks] == [
        "Master Agreement > Termination for convenience and continuity of service", "Fees", "Signatures"]
    assert blocks[-1].text == "Signatures"


@pytest.mark.parametrize("second", ["within 14 days of the request. Later claims are void.",
                                    "30 days after the request. Later claims are void."])
def test_sentence_across_pages_is_joined(second):
    first = "The customer receives a full refund if the claim reaches our office in Leeds no later than"
    pages = [[*lines(FILLER, first, y=690), (300, 760, "1")], [*lines(second, FILLER), (300, 760, "2")]]
    blocks = parse_document("a.pdf", draw(*pages))
    assert blocks[0].text.endswith(f"{first} {second.split('. ')[0]}.")
    assert blocks[1].page == 2 and blocks[1].text.startswith("Later claims")


def test_password_protected_pdf():
    with pytest.raises(ValueError, match="password-protected"):
        parse_document("a.pdf", draw(lines("Secret"), encrypt="hunter2"))


def test_pdf_without_text_is_empty():
    assert parse_document("scan.pdf", draw([])) == []


@pytest.mark.parametrize("name", ["a.pdf", "a.docx"])
@pytest.mark.parametrize("data", [b"", b"not a real file", b"%PDF-1.7\n garbage", b"PK\x03\x04 garbage"])
def test_corrupt_files(name, data):
    with pytest.raises(ValueError, match="damaged|empty"):
        parse_document(name, data)


def test_truncated_files_fail_cleanly_or_parse():
    word = docx.Document()
    word.add_paragraph("Hello there.")
    for name, data in (("a.pdf", draw(lines(FILLER))), ("a.docx", save(word))):
        for part in (0.3, 0.6, 0.95):
            try:
                parse_document(name, data[:int(len(data) * part)])
            except ValueError as error:
                assert "could not be read" in str(error)


def test_pdf_page_cap(monkeypatch):
    monkeypatch.setattr(dp, "MAX_PDF_PAGES", 2)
    with pytest.raises(ValueError, match="more than 2 pages"):
        parse_document("a.pdf", draw([], [], []))


def test_dense_pages_are_fast():
    grid = TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)])
    rows = [["Item", *[f"Col {c}" for c in "ABCDEFG"]]] + [[f"Item {i}", *[f"{i * 37}.50"] * 7] for i in range(105)]
    data = flow(Table(rows, style=grid), *[Paragraph(FILLER * 12, STYLES["BodyText"]) for _ in range(20)])
    parse_document("a.pdf", data)
    started = time.perf_counter()
    pages = parse_document("a.pdf", data)[-1].page
    assert (time.perf_counter() - started) / pages < 0.5  # about 0.1 s here; loose for slow CI


# --- DOCX ---

@pytest.mark.parametrize("bold", [True, False])
def test_docx_table_rows_carry_headers(bold):
    word = docx.Document()
    table = word.add_table(3, 2)
    fill_table(table, [("Region", "Revenue"), ("EMEA", "$4M"), ("APAC", "$4M")])
    if bold:
        for cell in table.rows[0].cells:
            cell.paragraphs[0].runs[0].bold = True
    assert [b.text for b in parse_document("a.docx", save(word))] == [
        "Region: EMEA | Revenue: $4M.", "Region: APAC | Revenue: $4M."]


def test_docx_merged_cells_and_table_header_flag():
    word = docx.Document()
    table = word.add_table(4, 3)
    fill_table(table, [("Staff", "", ""), ("Team", "Lead", "Site"), ("Sales", "Ana", "Pune"), ("", "Raj", "Oslo")])
    table.cell(0, 0).merge(table.cell(0, 2))
    table.cell(2, 0).merge(table.cell(3, 0))
    table.rows[1]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    assert [b.text for b in parse_document("a.docx", save(word))] == [
        "Staff.", "Team: Sales | Lead: Ana | Site: Pune.", "Team: Sales | Lead: Raj | Site: Oslo."]


def test_docx_headings_in_nested_tables():
    word = docx.Document()
    cell = word.add_table(1, 2).cell(0, 1)
    inner = cell.add_table(1, 1).cell(0, 0)
    inner.paragraphs[0].text = "Refund rules"
    inner.paragraphs[0].style = "Heading 2"
    inner.add_paragraph("Refunds take ten days.")
    block, = parse_document("a.docx", save(word))
    assert (block.section, block.text) == ("Refund rules", "Refunds take ten days.")


def test_docx_content_controls_and_tracked_changes():
    word = docx.Document()
    heading, body = word.add_heading("Liability", 1), word.add_paragraph("Liability is capped at ")
    for paragraph in (heading, body):  # wrap in a content control
        sdt, content = OxmlElement("w:sdt"), OxmlElement("w:sdtContent")
        paragraph._p.addprevious(sdt)
        sdt.append(content)
        content.append(paragraph._p)
    body._p.append(parse_xml(f'<w:del {nsdecls("w")}><w:r><w:delText>$1M</w:delText></w:r></w:del>'))
    body._p.append(parse_xml(f'<w:ins {nsdecls("w")}><w:r><w:t>$2M</w:t><w:br/><w:t>in total.</w:t></w:r></w:ins>'))
    block, = parse_document("a.docx", save(word))
    assert (block.section, block.text) == ("Liability", "Liability is capped at $2M in total.")


def test_docx_unstyled_and_custom_headings():
    word = docx.Document()
    word.add_heading("Handbook", 0)
    word.add_paragraph().add_run("Working hours").bold = True
    word.add_paragraph(FILLER)
    word.add_paragraph("3.1 Overtime")
    word.add_paragraph(FILLER)
    custom = word.styles.add_style("Corporate Section", docx.enum.style.WD_STYLE_TYPE.PARAGRAPH)
    custom.base_style = word.styles["Heading 1"]
    word.add_paragraph("Holidays", style=custom)
    word.add_paragraph(FILLER)
    assert [b.section for b in parse_document("a.docx", save(word))] == [
        "Handbook > Working hours", "3.1 Overtime", "Holidays"]


def test_docx_with_only_headings_keeps_text():
    word = docx.Document()
    word.add_heading("Agenda", 0)
    word.add_heading("Budget vote", 1)
    assert text_of(parse_document("a.docx", save(word))) == "Agenda > Budget vote"


@pytest.mark.parametrize("entry", ["word/document.xml", "word/media/image1.bin"])
def test_zip_bomb_is_rejected_quickly(entry):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        with archive.open(entry, "w", force_zip64=True) as out:
            for _ in range(201):
                out.write(bytes(1024 * 1024))
    started = time.perf_counter()
    with pytest.raises(ValueError, match="too large"):
        parse_document("a.docx", buf.getvalue())
    assert time.perf_counter() - started < 1


def test_other_office_files():
    ole = b"\xd0\xcf\x11\xe0" + bytes(600)
    with pytest.raises(ValueError, match=r"older Word format"):
        parse_document("a.docx", ole)
    with pytest.raises(ValueError, match="password-protected"):
        parse_document("a.docx", ole + "EncryptedPackage".encode("utf-16-le"))

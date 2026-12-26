"""BizQuery: semantic search and grounded Q&A over business documents."""
import html
import json
import os
import re
import sys
import threading
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import streamlit as st

ROOT = Path(__file__).parent
SAMPLES, INDEX = ROOT / "data" / "sample_docs", ROOT / "data" / "index"
RESULTS = ROOT / "eval" / "results.json"


def setting(name: str, default: str = "") -> str:
    """Environment variable first, then Streamlit secrets."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        return str(st.secrets.get(name, default))
    except Exception:  # no secrets file
        return default


# Who writes the answers: "hosted" (an API key is set), "local" (chat model on this machine, about 5 GB of
# memory) or "quote" (no model: show the best sentence). Linux servers are assumed small unless told otherwise.
API_KEY = setting("GROQ_API_KEY") or setting("LLM_API_KEY")
LOCAL = setting("BIZQUERY_GENERATOR", "0" if sys.platform == "linux" else "1") != "0"
WRITER = "hosted" if API_KEY else "local" if LOCAL else "quote"
MAX_FILES, MAX_PASSAGES = 25, 20_000  # per batch and per session, to protect a small shared host
MODES = {"Best match": "rerank", "Hybrid": "hybrid", "Meaning only": "vector", "Exact words only": "bm25"}
EXAMPLES = [("Leave policy", "How much vacation time does a full-time employee at Tandem Robotics get each year?"),
            ("Board minutes", "Who did the Meridian Health board name as the new COO?"),
            ("Data processing", "Where does Bluepeak Energy physically keep client data?"),
            ("Not in the documents", "How many patents does Oakfield Retail own?")]
VIEWS = {"Search": ":material/search: Search", "Library": ":material/folder_open: Library",
         "Benchmark": ":material/bar_chart: Benchmark"}

# Highlighter yellow is the brand: it marks the sentence behind an answer, and the one main action.
# Sources are drawn as sheets of paper, which stay light in both themes.
CSS = """<style>
.stApp{--hl:#FFE04A;--ink:#1E1C18;--surface:light-dark(#FFFFFF,#1F1D1A);--line:light-dark(#DDDAD3,#37342E);--soft:light-dark(#645F55,#ADA79B)}
.block-container{max-width:1160px;padding:3.25rem 2.5rem 5rem}
[data-testid=stHeader]{background:none;pointer-events:none}
[data-testid=stHeader] button{pointer-events:auto}
[data-testid=stStatusWidget]{display:none}
.stApp button[kind^=primary]{background:var(--hl);border-color:var(--hl);color:var(--ink);font-weight:600}
.stApp button[kind^=primary] *{color:var(--ink);font-weight:600}
.stApp button[kind^=primary]:hover{background:#FFD61F;border-color:#FFD61F}

/* sidebar */
.st-key-view [role=radiogroup]{gap:.25rem;width:100%}
.st-key-view,.st-key-view>div{width:100%}
.st-key-view label{width:100%;margin:0;padding:.6rem .75rem;border-radius:8px;cursor:pointer}
.st-key-view [role=radiogroup] label>div>div:first-child:not([data-testid=stMarkdownContainer]){display:none}
.st-key-view [role=radiogroup]>div,.st-key-view label>div{width:100%}
.st-key-view label p{font-size:1rem}
.st-key-view label:hover{background:rgba(255,255,255,.07)}
.st-key-view label:has(input:checked){background:rgba(255,255,255,.12)}
.st-key-view label:has(input:checked) p{font-weight:600}
.st-key-view label:has(input:focus-visible){outline:2px solid var(--hl)}
.bq.brand{font-size:1.4rem;font-weight:700;letter-spacing:-.025em;padding:.25rem .75rem 1.25rem}
.bq.brand span{background:var(--hl);color:var(--ink);padding:.02em .22em;border-radius:3px;margin-left:.06em}
.bq.stock{padding:1.25rem .75rem 0;font-size:.875rem;color:#ADA79B}
.bq.stock b{display:block;color:#fff;font-size:1.75rem;font-weight:700;letter-spacing:-.03em;line-height:1.2}
.bq.stock .bar{display:flex;gap:3px;height:6px;margin:.75rem 0 .5rem}
.bq.stock .bar i{border-radius:3px;background:var(--hl)}
.bq.stock .bar i+i{background:#7D7668}

/* search field: one surface holding the input and the button */
.st-key-search{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:.45rem;box-shadow:0 10px 30px -18px rgba(30,28,24,.45)}
.st-key-search:focus-within{border-color:light-dark(#3A362F,#B8AF9C)}
.st-key-search [data-testid=stHorizontalBlock]{flex-wrap:nowrap;gap:.45rem}
.st-key-search [data-testid=stColumn]{min-width:0;flex:1 1 auto;width:auto}
.st-key-search [data-testid=stColumn]:last-child{flex:0 0 6.25rem}
.st-key-search [data-testid=stTextInputRootElement],.st-key-search [data-testid=stTextInputRootElement] *{background:transparent;border:0;box-shadow:none}
.st-key-search [data-testid=stTextInputRootElement],.st-key-search button{height:3rem}
.st-key-search input{font-size:1.0625rem;padding:0 .85rem}
.st-key-search [data-testid=InputInstructions]{display:none}

.st-key-start-upload{padding-top:.75rem}
.st-key-start-upload [data-testid=stFileUploaderDropzone]{min-height:9rem;padding:1.5rem;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:.6rem;border:2px dashed light-dark(#B9B3A6,#4C483F);border-radius:14px}
.st-key-start-upload [data-testid=stFileUploaderDropzone]>*{margin:0;flex:none;width:auto;height:auto}
.st-key-start-upload [data-testid=stFileUploaderDropzone]:hover{border-color:light-dark(#3A362F,#B8AF9C)}
.st-key-start-upload [data-testid=stFileUploaderDropzone] button{background:var(--hl);border-color:var(--hl);color:var(--ink);font-weight:600;padding:.6rem 1.1rem}

/* example questions */
[class*=st-key-example-] button{height:auto;min-height:8rem;width:100%;padding:1rem 1.1rem;background:var(--surface);border:1px solid var(--line);border-radius:12px;align-items:flex-start;justify-content:flex-start;transition:transform .15s,border-color .15s}
[class*=st-key-example-] button *{text-align:left;justify-content:flex-start}
[class*=st-key-example-] button>div,[class*=st-key-example-] button>span{width:100%}
[class*=st-key-example-] button p{line-height:1.45;white-space:normal;overflow:visible;text-overflow:clip;display:block;-webkit-line-clamp:none}
[class*=st-key-example-] button *{white-space:normal}
[class*=st-key-example-] button p strong{display:block;font-size:.875rem;font-weight:500;color:var(--soft);margin-bottom:.3rem}
[class*=st-key-example-] button:hover{border-color:light-dark(#3A362F,#B8AF9C);transform:translateY(-2px)}

.bq{line-height:1.6;overflow-wrap:anywhere}
.bq .soft{color:var(--soft)}
.bq .small{font-size:.875rem}
.bq mark{background:var(--hl);color:var(--ink);padding:.12em .2em;border-radius:2px;-webkit-box-decoration-break:clone;box-decoration-break:clone}
.bq.hero{padding:2.75rem 0 .5rem}
.bq.hero .title{font-size:clamp(2.3rem,4.6vw,3.6rem);font-weight:700;letter-spacing:-.04em;line-height:1.04;text-wrap:balance}
.bq.hero .sub{margin-top:1rem;font-size:1.125rem;color:var(--soft);max-width:34rem}
.bq.page{padding-bottom:.75rem}
.bq.page .title{font-size:2rem;font-weight:700;letter-spacing:-.03em;line-height:1.2}

/* paper */
.bq.sheet{background:#FEFEFC;color:#2B2823;border-radius:4px;padding:1.9rem 2rem 2.1rem;box-shadow:0 1px 2px rgba(30,28,24,.12),0 18px 40px -22px rgba(30,28,24,.5);line-height:1.75;font-size:.9688rem}
.bq.sheet .file{display:flex;gap:.65rem;align-items:center;font-size:.875rem;color:#6A6459;border-bottom:1px solid #E8E5DF;padding-bottom:.9rem;margin-bottom:1.2rem;line-height:1.4}
.bq.sheet h3{font-size:1.2rem;font-weight:700;letter-spacing:-.015em;margin:0 0 .6rem;padding:0;color:#1E1C18;line-height:1.3}
.bq .type{flex:none;font-size:.75rem;font-weight:700;padding:.12rem .4rem;border-radius:4px;background:#FBE3DF;color:#9B2C1B}
.bq .type.docx{background:#F5E8BF;color:#6A4D00}
.bq.sheet.demo{transform:rotate(1.6deg);margin:2.25rem .5rem 0 1rem}

/* results */
.bq.answer{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:1.6rem 1.75rem 1.7rem}
.bq.answer .reply{font-size:1.125rem;line-height:1.65;white-space:pre-wrap}
.bq.answer .reply+.soft{margin-top:.6rem}
.bq.count{display:flex;justify-content:space-between;align-items:baseline;gap:1rem;padding:.75rem 0 .1rem}
.bq.count .head{font-weight:600}
.bq.hit{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:.9rem 1.1rem}
.bq.hit .top{display:flex;gap:.6rem;align-items:center}
.bq.hit .name{font-weight:600;line-height:1.4}
.bq.hit summary{cursor:pointer;list-style:none}
.bq.hit summary::-webkit-details-marker{display:none}
.bq.hit summary:focus-visible{outline:2px solid #777062;outline-offset:6px;border-radius:4px}
.bq.hit .peek{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;margin-top:.45rem;color:var(--soft)}
.bq.hit details[open] .peek{display:block;color:inherit}
.bq.hit .peek b{font-weight:600;color:light-dark(#1E1C18,#F1EEE8)}

/* benchmark */
.bq.versus{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:1rem}
.bq.versus>div{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:1.4rem 1.5rem 1.5rem}
.bq .n{font-size:2.9rem;font-weight:700;letter-spacing:-.045em;line-height:1.1}
.bq .meter{display:grid;grid-template-columns:4rem 1fr 3.4rem;gap:.7rem;align-items:center;font-size:.875rem;margin-top:.55rem}
.bq .meter:first-of-type{margin-top:1.1rem}
.bq .meter i{display:block;height:10px;border-radius:3px;background:light-dark(#ADA79B,#5F5A50);min-width:3px}
.bq .meter.now i{background:var(--hl);box-shadow:inset 0 0 0 1px rgba(30,28,24,.18)}
.bq .meter span:last-child{text-align:right}
.bq.strip{display:flex;flex-wrap:wrap;gap:1.25rem 3rem;padding:1rem .1rem .5rem}
.bq.strip b{display:block;font-size:1.35rem;font-weight:700;letter-spacing:-.02em;line-height:1.3}
.bq.scroll{overflow-x:auto;background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:.5rem 1.5rem .75rem}
.bq table{width:100%;border-collapse:collapse}
.bq th{font-weight:500;color:var(--soft);font-size:.875rem}
.bq th,.bq td{text-align:right;padding:.7rem 0 .7rem 1rem;border:0;border-bottom:1px solid var(--line);white-space:nowrap}
.bq tr:last-child td{border-bottom:0}
.bq th:first-child,.bq td:first-child{text-align:left;padding-left:0}
.bq tr.best td{font-weight:700}
@media(max-width:800px){
.block-container{padding:3.5rem 1.1rem 4rem}
.bq.hero{padding-top:1rem}
.bq.sheet.demo{display:none}
.bq.sheet{padding:1.4rem 1.3rem}
[class*=st-key-example-] button{min-height:0}
}
@media(prefers-reduced-motion:reduce){[class*=st-key-example-] button{transition:none}}
</style>"""


def markup(body: str, kind: str = ""):
    """st.html, unlike st.markdown, never interprets document text as Markdown or math."""
    st.html(f'<div class="bq {kind}">{body}</div>')


@st.cache_resource(show_spinner="Loading search models...")
def load_models():
    return Embedder(), Reranker()


@st.cache_resource(show_spinner="Loading answer model (first run downloads about 3 GB)...")
def load_generator():
    return Generator(), threading.Lock()  # one generation at a time across visitors


@st.cache_resource(show_spinner="Opening the sample library...")
def sample_library():
    engine = SearchEngine(*load_models())
    if not engine.load(INDEX) and SAMPLES.exists():
        engine.add_documents(read_folder(SAMPLES))
        try:
            engine.save(INDEX)
        except OSError:
            pass  # read-only host: keep the index in memory
    return engine


def current_engine():
    if "engine" not in st.session_state:
        st.session_state.engine = SearchEngine(*load_models())  # empty, and private to this session
    return st.session_state.engine


def highlight(text: str, query: str) -> str:
    terms = sorted({t for t in tokenize(query) if len(t) > 2}, key=len, reverse=True)
    if not terms:
        return html.escape(text)
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, terms)) + r")(?:s|es|ed|ing)?\b", re.I)
    out, last = [], 0
    for m in pattern.finditer(text):
        out += [html.escape(text[last:m.start()]), "<b>", html.escape(m.group()), "</b>"]
        last = m.end()
    return "".join(out) + html.escape(text[last:])


def passage(text: str, query: str, quote: str) -> str:
    """Passage text with the sentence behind the answer highlighted, or else the query words in bold."""
    before, found, after = text.partition(quote) if quote else (text, "", "")
    if found:
        return f"{html.escape(before)}<mark>{html.escape(found)}</mark>{html.escape(after)}"
    return highlight(text, query)


def location(engine, chunk) -> tuple[str, str]:
    """Escaped file name, and escaped page and section."""
    place = [f"Page {chunk.page}"] if chunk.page else []
    if chunk.section:
        place.append(chunk.section)
    return html.escape(engine.docs[chunk.doc_id]["name"]), html.escape(" · ".join(place))


# ---- search ------------------------------------------------------------
def make_answer(engine, query, hits, slot):
    generator, lock = None, nullcontext()
    if WRITER == "hosted":
        generator = HostedGenerator(API_KEY, setting("LLM_BASE_URL", BASE_URL), setting("LLM_MODEL", MODEL))
    elif WRITER == "local":
        try:
            generator, lock = load_generator()
        except Exception:  # download failed or out of memory: quoting still works
            st.warning("The answer model could not be loaded, so answers are quoted from the documents.")

    def stream(text):
        slot.html(f'<div class="bq answer"><div class="reply">{html.escape(text)}</div></div>')

    slot.html('<div class="bq answer"><div class="reply soft">Reading your documents...</div></div>')
    with lock:
        try:
            return answer_question(query, hits, engine.reranker, generator, on_text=stream)
        except HostedError as exc:
            st.warning(f"{exc} Here is the closest sentence from your documents instead.")
            return answer_question(query, hits, engine.reranker, min_relevance=float("-inf"))


def request_key(engine, query, k, mode, allowed, want_answer):
    return query, k, mode, tuple(sorted(allowed or ())), want_answer, tuple(engine.docs)


def run_search(engine, query, k, mode, allowed, want_answer, slot):
    """Search once per distinct request; reruns caused by other widgets reuse the result."""
    key = request_key(engine, query, k, mode, allowed, want_answer)
    if st.session_state.get("last", (None,))[0] != key:
        hits, timing = engine.search(query, k, mode, allowed)
        answer = None
        if want_answer:
            # Answers always read the best-ranked passages, whatever method the list below uses.
            best = engine.search(query, max(k, CONTEXT_PASSAGES), "rerank", allowed)[0]
            answer = make_answer(engine, query, best, slot)
        st.session_state.last = (key, hits, timing, answer)
    return st.session_state.last[1:]


def file_type(engine, chunk) -> str:
    kind = html.escape(engine.docs[chunk.doc_id]["type"])
    return f'<span class="type {kind.lower()}">{kind}</span>'


def show_answer(answer, slot):
    if answer.found:
        body = f'<div class="reply">{html.escape(answer.text)}</div>'
    else:
        body = (f'<div class="reply">{html.escape(answer.text)}</div>'
                '<div class="soft">The closest passages are listed here in case they help.</div>')
    slot.html(f'<div class="bq answer">{body}</div>')


def show_sheet(engine, chunk, query, quote):
    """The source passage drawn as the page it came from."""
    name, place = location(engine, chunk)
    heading = html.escape(chunk.section.split(" > ")[-1])
    page = f", page {chunk.page}" if chunk.page else ""
    markup(f'<div class="file">{file_type(engine, chunk)}<span>{name}{page}</span></div>'
           f'{f"<h3>{heading}</h3>" if heading else ""}<div>{passage(chunk.text, query, quote)}</div>', "sheet")


def set_query(text):
    st.session_state.query = text


def start_view(engine):
    """First screen: nothing is loaded until the visitor uploads something."""
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        markup('<div class="title">Upload documents, ask questions</div><div class="sub">Add your PDF or Word files. '
               'BizQuery answers from them and shows the page each answer came from.</div>', "hero")
    with right:
        markup('<div class="file"><span class="type">PDF</span><span>Your_document.pdf</span></div>'
               '<h3>Payment terms</h3><div><mark>Undisputed invoices fall due 45 days from the date of receipt.</mark> '
               'Any change to this arrangement is communicated in writing before it takes effect.</div>', "sheet demo")
    with st.container(key="start-upload"):
        upload_box(engine)
    samples_button("No files at hand? Try the sample documents")


def search_view(engine):
    if not engine.docs:
        start_view(engine)
        return
    show_problems()
    idle = not st.session_state.get("query", "").strip()
    if idle:
        total = len(engine.docs)
        markup(f'<div class="title">Ask your {"document" if total == 1 else "documents"}</div><div class="sub">'
               f'{total:,} {"document is" if total == 1 else "documents are"} ready. '
               'Add or remove files in Library.</div>', "hero")
    with st.form("search-form", border=False), st.container(key="search"):
        field, button = st.columns([5, 1])
        query = field.text_input("Question", key="query", max_chars=500, label_visibility="collapsed",
                                 placeholder="Ask about your documents").strip()
        button.form_submit_button("Search", type="primary", width="stretch")
    with st.popover("Search options", type="tertiary", icon=":material/tune:"):
        names = {d: v["name"] for d, v in engine.docs.items()}
        only = st.multiselect("Search in", list(names), format_func=names.get, placeholder="All documents")
        mode = MODES[st.selectbox("Match by", list(MODES))]
        k = st.slider("Passages to show", 3, 15, 5)
        want_answer = st.toggle("Answer the question", value=True, help="Turn off to list passages only.")

    if not query:
        if st.session_state.get("samples"):
            for i, column in enumerate(st.columns(len(EXAMPLES))):
                topic, example = EXAMPLES[i]
                column.button(f"**{topic}** {example}", key=f"example-{i}", on_click=set_query, args=(example,),
                              width="stretch")
            st.caption("These are sample documents about fictional companies. Clear them in Library to use only your own.")
        return

    allowed = set(only) or None
    left, right = st.columns([1, 1], gap="large")
    slot = left.empty()  # the reply streams in here
    hits, timing, answer = run_search(engine, query, k, mode, allowed, want_answer, slot)
    found = bool(answer and answer.found)
    if not hits and not found:
        slot.info("No passages contain these words. Try different wording, or match by meaning.")
        return
    source = answer.source.chunk if found else hits[0].chunk
    with right:
        show_sheet(engine, source, query, answer.quote if found else "")
    with left:
        if answer:
            show_answer(answer, slot)
        rest = [h for h in hits if h.chunk != source]
        searched = sum(engine.docs[d]["chunks"] for d in allowed) if allowed else len(engine.chunks)
        markup(f'<span class="head">{"Other matches" if rest else "No other matches"}</span><span class="soft small">'
               f'{searched:,} passages searched in {max(timing.get("total_ms", 0), 1):.0f} ms</span>', "count")
        for hit in rest:
            name, place = location(engine, hit.chunk)
            markup(f'<details><summary><div class="top">{file_type(engine, hit.chunk)}<span class="name">{name}</span></div>'
                   f'<div class="small soft">{place}</div><div class="peek">{passage(hit.chunk.text, query, "")}</div>'
                   '</summary></details>', "hit")


# ---- library -----------------------------------------------------------
def show_problems():
    """Files from the last upload that were not added, and why."""
    for name, text in st.session_state.pop("problems", []):
        markup(f'<div class="name">{html.escape(name)}</div><div class="small soft">{html.escape(text)}</div>', "hit")


def problem(status: str) -> str:
    if status == "duplicate":
        return "Already in the library, skipped"
    if status.startswith("failed"):
        return "Could not be read. The file may be damaged or password-protected."
    return status[:1].upper() + status[1:]


def library_changed(engine, notice=""):
    """Swap in the engine, reset the uploader and table selection, and rerun."""
    st.session_state.engine = engine
    st.session_state.revision = st.session_state.get("revision", 0) + 1
    if not engine.docs:
        st.session_state.samples = False
    if notice:
        st.toast(notice)
    st.rerun()


def samples_button(label):
    if SAMPLES.exists() and st.button(label, type="tertiary", icon=":material/science:",
                                      help="120 generated documents about fictional companies."):
        st.session_state.samples = True
        library_changed(sample_library().clone(), "Sample documents loaded")


def upload_box(engine):
    """Files are indexed as soon as they are chosen."""
    files = st.file_uploader("Add PDF or Word files", type=["pdf", "docx"], accept_multiple_files=True,
                             key=f"files-{st.session_state.get('revision', 0)}", help=f"Up to {MAX_FILES} files at a time.")
    st.caption("Files stay in memory and are gone when you refresh or close the page."
               + (" To write answers, your question and the matching passages are sent to an outside AI service."
                  if WRITER == "hosted" else ""))
    show_problems()
    if not files:
        return
    if len(files) > MAX_FILES:
        st.error(f"Add at most {MAX_FILES} files at a time. You chose {len(files)}, so nothing was added.")
        return
    bar = st.progress(0.0, "Reading documents...")
    updated = engine.clone()  # kept only if the result is within the limit
    report = updated.add_documents(
        [(f.name, f.getvalue()) for f in files],
        lambda p, _: bar.progress(p, "Preparing for search..." if p >= 1 else
                                  f"Read {round(p * len(files))} of {len(files)} documents"))
    bar.empty()
    if len(updated.chunks) > MAX_PASSAGES:
        st.session_state.problems = [("Nothing was added", f"These files would take the library past {MAX_PASSAGES:,} "
                                      "passages. Remove some documents or add fewer files.")]
        library_changed(engine)
    st.session_state.problems = [(r["name"], problem(r["status"])) for r in report if r["status"] != "indexed"]
    added = len(report) - len(st.session_state.problems)
    library_changed(updated, f"Added {added} {'document' if added == 1 else 'documents'}" if added else "")


def library_view(engine):
    markup('<div class="title">Library</div><div class="soft">Add PDF or Word files, then ask about them in Search. '
           'Only you can see your uploads, and they are cleared when this session ends.</div>', "page")
    upload_box(engine)

    if engine.docs:
        total = len(engine.docs)
        markup(f'<span class="head">{total:,} {"document" if total == 1 else "documents"}</span>'
               f'<span class="soft">{len(engine.chunks):,} passages</span>', "count")
        ids = list(reversed(engine.docs))  # newest first
        table = [{"Document": d["name"], "Type": d["type"], "Words": d["words"], "Passages": d["chunks"]} for d in map(engine.docs.get, ids)]
        picked = st.dataframe(table, hide_index=True, width="stretch", on_select="rerun", selection_mode="multi-row",
                              column_config={"Document": st.column_config.TextColumn(width="large")}, height=420 if total > 11 else "auto",
                              key=f"docs-{st.session_state.get('revision', 0)}").selection.rows
        with st.container(horizontal=True):
            label = f"Remove selected ({len(picked)})" if picked else "Remove selected"
            if st.button(label, disabled=not picked):
                for row in picked:
                    engine.remove_document(ids[row])
                library_changed(engine, f"Removed {len(picked)} {'document' if len(picked) == 1 else 'documents'}")
            with st.popover("Clear library"):
                st.write("Remove every document from this session?")
                if st.button("Yes, clear it", type="primary"):
                    library_changed(SearchEngine(engine.embedder, engine.reranker), "Library cleared")
    else:
        samples_button("Load the sample documents")


# ---- benchmark ---------------------------------------------------------
def benchmark_view():
    try:
        r = json.loads(RESULTS.read_text())
    except (OSError, ValueError):
        r = {}
    retrieval, qa, abstention = (r.get(key) or {} for key in ("retrieval", "qa", "abstention"))
    if not retrieval:
        st.info("No benchmark results yet. Create them with: python eval/benchmark.py")
        return
    old = retrieval.get("Original pipeline") or {}
    new = retrieval.get("Hybrid + reranker") or {}

    def percent(value):
        return "–" if value is None else f"{value:.1%}"

    def meter(label, value, now=False):
        return (f'<div class="meter{" now" if now else ""}"><span class="soft">{label}</span>'
                f'<i style="width:{value * 100:.1f}%"></i><span>{percent(value)}</span></div>')

    def versus(title, now, before):
        if now is None:
            return ""
        bars = "" if before is None else meter("Before", before) + meter("Now", now, True)
        return f'<div><div class="n">{percent(now)}</div><div>{title}</div>{bars}</div>'

    markup('<div class="title">Benchmark</div><div class="soft">The first version of this project against the current one, '
           'on the same questions.</div>', "page")
    markup(versus("of answerable questions answered correctly", qa.get("accuracy"), qa.get("original_accuracy"))
           + versus("have the right passage ranked first", new.get("hit@1"), old.get("hit@1"))
           + versus("have it in the top five", new.get("hit@5"), old.get("hit@5")), "versus")
    facts = [("search time, 95th percentile", new.get("p95_ms"), "{:.0f} ms"),
             ("correct when it gives an answer, trick questions included", qa.get("precision_when_answered"), "{:.1%}"),
             ("of unanswerable questions declined, the main weakness", abstention.get("unanswerable_rejected"), "{:.0%}")]
    markup("".join(f'<div><b>{fmt.format(v)}</b><span class="soft small">{label}</span></div>'
                   for label, v, fmt in facts if v is not None), "strip")

    rows = []
    for name, row in retrieval.items():
        row = row or {}
        mrr, p95 = row.get("mrr@10"), row.get("p95_ms")
        rows.append(f'<tr{" class=best" if row is new else ""}><td>{html.escape(name)}</td><td>{percent(row.get("hit@1"))}</td>'
                    f'<td>{percent(row.get("hit@5"))}</td><td>{"–" if mrr is None else f"{mrr:.3f}"}</td>'
                    f'<td>{"–" if p95 is None else f"{p95:.0f} ms" if p95 >= 1 else "under 1 ms"}</td></tr>')
    markup("<table><tr><th>Method</th><th>Top 1</th><th>Top 5</th><th>MRR@10</th><th>p95</th></tr>"
           + "".join(rows) + "</table>", "scroll")
    if r.get("test_questions") and r.get("documents"):
        st.caption(f"{r['test_questions']:,} test questions over {r['documents']:,} generated documents. A passage counts "
                   "only if it is from the right company's document and contains the sentence that answers the question. "
                   f"Measured {r.get('date', '')} on {r.get('machine', 'an unknown machine')}.")


# ---- page --------------------------------------------------------------
st.set_page_config(page_title="BizQuery", page_icon=":material/manage_search:", layout="wide")
st.html(CSS)
st.session_state.query = st.session_state.get("query", "")  # keep the question while another view is open
with st.sidebar:
    markup("Biz<span>Query</span>", "brand")
    view = st.radio("View", list(VIEWS), key="view", format_func=VIEWS.get, label_visibility="collapsed")
with st.spinner("Starting up..."):  # PyTorch takes seconds to import, so the header is drawn first
    from src.bm25 import tokenize
    from src.embeddings import Embedder, Reranker
    from src.engine import SearchEngine, read_folder
    from src.hosted import BASE_URL, MODEL, HostedError, HostedGenerator
    from src.llm_handler import CONTEXT_PASSAGES, Generator, answer_question
engine = current_engine()
with st.sidebar:
    kinds = [d["type"] for d in engine.docs.values()]
    pdf, word = kinds.count("PDF"), kinds.count("DOCX")
    markup(f'<b>{len(kinds):,}</b>{"document" if len(kinds) == 1 else "documents"} in your library'
           + (f'<div class="bar"><i style="flex:{pdf}"></i><i style="flex:{word}"></i></div>{pdf:,} PDF, {word:,} Word'
              if kinds else ""), "stock")
if view == "Search":
    search_view(engine)
elif view == "Library":
    library_view(engine)
else:
    benchmark_view()

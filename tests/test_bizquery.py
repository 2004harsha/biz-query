import io

import numpy as np
import pytest
from docx import Document
from reportlab.pdfgen import canvas

from eval.benchmark import contains
from src.bm25 import BM25, tokenize
from src.chunker import chunk_blocks
from src.document_processor import Block, parse_document
from src.engine import MODES, SearchEngine
from src.llm_handler import BROAD, MIN_ANSWERABLE, NOT_FOUND_TEXT, answer_question, clean, is_grounded, repair_numbers


class FakeEmbedder:
    """Hashed bag of words: deterministic and needs no model download."""
    name = "fake"

    def embed_query(self, query):
        return self.embed([query])

    def embed(self, texts):
        out = np.zeros((len(texts), 256), "float32")
        for i, t in enumerate(texts):
            for w in tokenize(t):
                out[i, sum(map(ord, w)) % 256] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    def count_tokens(self, text):
        return len(text.split())


class FakeReranker:
    def score(self, query, passages):
        q = set(tokenize(query))
        return np.array([len(q & set(tokenize(p))) - 1.0 for p in passages])


def docx(*parts):
    d = Document()
    for heading, text in parts:
        d.add_heading(heading, 1)
        d.add_paragraph(text)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def pdf(pages):
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for heading, text in pages:
        c.setFont("Helvetica-Bold", 18)
        c.drawString(72, 750, heading)
        c.setFont("Helvetica", 10)
        c.drawString(72, 720, text)
        c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture
def engine():
    e = SearchEngine(FakeEmbedder(), FakeReranker())
    e.add_documents([("Leave_Policy.docx", docx(("Annual leave", "Staff receive 24 days of vacation."))),
                     ("Contract.pdf", pdf([("Payment", "Invoices are due in 45 days."), ("Law", "Courts of Leeds decide disputes.")]))])
    return e


def test_pdf_keeps_pages_and_headings():
    blocks = parse_document("a.PDF", pdf([("Payment", "Invoices are due in 45 days."), ("Law", "Courts of Leeds.")]))
    assert [(b.page, b.section) for b in blocks] == [(1, "Payment"), (2, "Law")]


def test_docx_reads_tables():
    d = Document()
    table = d.add_table(1, 2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Region", "EMEA"
    buf = io.BytesIO()
    d.save(buf)
    assert parse_document("t.docx", buf.getvalue())[0].text == "Region | EMEA."


def test_chunks_respect_limit_and_lose_nothing():
    words = [f"w{i}" for i in range(500)]
    text = " ".join(words[:300]) + ". " + ". ".join(w.upper() for w in words[300:]) + "."
    chunks = chunk_blocks("d", "T", [Block(text, 1, "S")], lambda s: len(s.split()), max_tokens=50)
    assert all(len(c.text.split()) <= 50 for c in chunks)
    seen = " ".join(c.text for c in chunks).lower().replace(".", "").split()
    assert set(words) <= set(seen)


def test_unbroken_text_is_split():
    chunks = chunk_blocks("d", "T", [Block("x" * 1000, 1, "")], len, max_tokens=100)
    assert "".join(c.text for c in chunks) == "x" * 1000


def test_bm25_handles_empty_and_ranks_match():
    assert len(BM25([]).scores("x")) == 0
    assert BM25(["apple pie", "banana split", "cherry"]).scores("banana").argmax() == 1


@pytest.mark.parametrize("mode", MODES)
def test_search_modes(engine, mode):
    hits, timing = engine.search("vacation days staff", mode=mode)
    assert "24 days" in hits[0].chunk.text and timing["total_ms"] > 0


@pytest.mark.parametrize("mode", MODES)
def test_document_filter(engine, mode):
    wanted = next(d for d, v in engine.docs.items() if v["name"] == "Contract.pdf")
    hits, _ = engine.search("days", mode=mode, doc_ids={wanted})
    assert hits and {h.chunk.doc_id for h in hits} == {wanted}


def test_duplicate_and_corrupt_files(engine):
    data = docx(("A", "Brand new text."))
    report = engine.add_documents([("bad.pdf", b"not a pdf"), ("n.docx", data), ("copy.docx", data)])
    assert report[0]["status"].startswith("failed")
    assert [r["status"] for r in report[1:]] == ["indexed", "duplicate"]


def test_interrupted_upload_leaves_library_unchanged(engine):
    class Interrupt(BaseException):
        pass

    def stop(done, name):
        raise Interrupt
    files = [("new.docx", docx(("A", "Interrupted text.")))]
    with pytest.raises(Interrupt):
        engine.add_documents(files, stop)
    assert len(engine.docs) == 2
    assert engine.add_documents(files)[0]["status"] == "indexed"


def test_clone_is_isolated_and_removal_works(engine):
    other = engine.clone()
    for doc_id in list(other.docs):
        other.remove_document(doc_id)
    assert other.search("vacation")[0] == []
    assert len(engine.docs) == 2 and engine.search("vacation")[0]


def test_save_and_load(engine, tmp_path):
    engine.save(tmp_path)
    loaded = SearchEngine(FakeEmbedder(), FakeReranker())
    assert loaded.load(tmp_path)
    assert loaded.search("vacation")[0][0].chunk == engine.search("vacation")[0][0].chunk


def test_index_from_another_model_is_rejected(engine, tmp_path):
    engine.save(tmp_path)
    other = SearchEngine(FakeEmbedder(), FakeReranker())
    other.embedder.name = "different"
    assert not other.load(tmp_path)


class FakeGenerator:
    def __init__(self, text, gate=MIN_ANSWERABLE + 1):
        self.text, self.gate, self.asked = text, gate, 0

    def answerable(self, passages, question):
        return self.gate

    def generate(self, passages, question, on_text=None):
        self.asked += 1
        if on_text:
            on_text(self.text[:5])
            on_text(self.text)
        return self.text


def ask(engine, generator, q="vacation days staff receive", **options):
    return answer_question(q, engine.search(q)[0], engine.reranker, generator, **options)


def test_grounding_checks_numbers_only():
    assert is_grounded("Employees get 24 days off.", "Staff receive 24 days.")
    assert is_grounded("It costs $1500.", "The fee is $1,500.")
    assert is_grounded("1. Leave\n2. Pay", "Leave and pay.")
    assert not is_grounded("25 days", "Staff receive 24 days.")
    assert not is_grounded(" ", "x")


def test_clean_strips_markdown_and_references():
    assert clean("## Leave\n**Staff** get `24` days [1], [2].\n- Paid [3]") == "Leave\nStaff get 24 days.\n• Paid"


@pytest.mark.parametrize("question, broad", [("who is asha", True), ("summarise this resume", True),
                                             ("what is her cgpa", False)])
def test_broad_questions(question, broad):
    assert bool(BROAD.search(question)) == broad


def test_generated_answer_streams_and_cites_its_source(engine):
    seen = []
    answer = ask(engine, FakeGenerator("Staff get **24 days** of vacation [1]."), on_text=seen.append)
    assert (answer.text, answer.method, answer.found) == ("Staff get 24 days of vacation.", "generated", True)
    assert answer.quote == "Staff receive 24 days of vacation." and answer.source.chunk.title == "Leave Policy"
    assert seen == ["Staff", "Staff get 24 days of vacation."]


def test_split_numbers_are_rejoined_only_when_in_the_passages():
    assert repair_numbers("8. 61 and 18, 000", "CGPA 8.61, 18,000 images") == "8.61 and 18,000"
    assert repair_numbers("in 2024, 500 users", "2024 had 500 users") == "in 2024, 500 users"


def test_sentence_with_invented_number_is_dropped(engine):
    answer = ask(engine, FakeGenerator("Staff receive 24 days of vacation. They also get 99 sick days."))
    assert answer.text == "Staff receive 24 days of vacation."


def test_declines_below_the_gate_without_generating(engine):
    generator = FakeGenerator("24 days", gate=MIN_ANSWERABLE - 0.1)
    answer = ask(engine, generator)
    assert not answer.found and answer.text == NOT_FOUND_TEXT and generator.asked == 0


def test_ungrounded_generation_falls_back_to_quote(engine):
    answer = ask(engine, FakeGenerator("99 days"))
    assert answer.method == "quoted" and "24 days" in answer.text


def test_irrelevant_question_is_refused(engine):
    q = "zebra migration"
    assert not answer_question(q, engine.search(q)[0], engine.reranker).found


def test_benchmark_value_matching():
    assert contains("20", "Full-time staff receive 20 days of leave each year.") and contains("20", "a 20-day limit")
    assert contains("Omar Haddad", "The board named Omar Haddad.") and contains("$39 million", "It made $39 million.")
    assert not contains("$39", "It made $39 million.") and not contains("5", "5 %")
    assert contains("$0.45", "It is $0.45.")
    assert not contains("20", "120 days") and not contains("5", "5%") and not contains("20", "20.5")

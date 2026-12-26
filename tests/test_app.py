"""Drives the real app.py through Streamlit's AppTest, with small fake models instead of downloads."""
import html
import io
import json
import re
from pathlib import Path

import numpy as np
import pytest
import streamlit as st
from docx import Document
from streamlit.testing.v1 import AppTest

import src.embeddings
import src.engine
import src.llm_handler
from src.bm25 import tokenize

APP = Path(__file__).parents[1] / "app.py"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
calls = []


class FakeEmbedder:
    name = "fake"

    def embed(self, texts):
        out = np.full((len(texts), 256), 1e-3, "float32")
        for i, text in enumerate(texts):
            for word in tokenize(text):
                out[i, sum(map(ord, word)) % 256] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def embed_query(self, query):
        calls.append(query)
        return self.embed([query])

    def count_tokens(self, text):
        return len(text.split())


class FakeReranker:
    def score(self, query, passages):
        words = set(tokenize(query))
        return np.array([2.0 * len(words & set(tokenize(p))) - 2 for p in passages])


def docx(heading, text):
    doc = Document()
    doc.add_heading(heading, 1)
    doc.add_paragraph(text)
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


SAMPLES = [("Acme_Leave.docx", docx("Leave", "Full-time staff receive 25 vacation days.")),
           ("Acme_Security.docx", docx("Access", "Passwords must contain 14 characters."))]


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("BIZQUERY_GENERATOR", "0")
    for name in ("GROQ_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(src.embeddings, "Embedder", FakeEmbedder)
    monkeypatch.setattr(src.embeddings, "Reranker", FakeReranker)
    monkeypatch.setattr(src.engine, "read_folder", lambda folder: SAMPLES)
    monkeypatch.setattr(src.engine.SearchEngine, "load", lambda self, folder: False)
    monkeypatch.setattr(src.engine.SearchEngine, "save", lambda self, folder: None)
    st.cache_resource.clear()
    calls.clear()
    yield click(open_app(), "Try the sample documents")
    st.cache_resource.clear()


def open_app():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    return at


def page(at):
    assert not at.exception
    return "\n".join(e.proto.body for e in at.get("html"))


def ask(at, text):
    show(at, "Search")
    at.text_input(key="query").set_value(text)
    return click(at, "Search")


def show(at, view):
    if at.radio(key="view").value != view:
        at.radio(key="view").set_value(view).run()
    return at


def click(at, label):
    next(b for b in at.button if b.label.endswith(label)).click()
    return at.run()


def upload(at, *files):
    show(at, "Library")
    at.file_uploader[0].set_value([(name, data, DOCX) for name, data in files])
    return at.run()


def documents(at):
    return re.search(r"<b>([\d,]+)</b>documents? in your library", page(at)).group(1)


def test_starts_empty_then_upload_and_ask(app):
    fresh = open_app()
    assert documents(fresh) == "0" and "Upload documents" in page(fresh)
    fresh.file_uploader[0].set_value([("Pets.docx", docx("Pets", "Dogs are allowed on Fridays."), DOCX)])
    fresh.run()
    assert documents(fresh) == "1"
    assert "Dogs are allowed on Fridays." in page(ask(fresh, "Are dogs allowed on Fridays?"))


def test_first_screen_offers_examples_and_running_one_searches(app):
    click(app, "How much vacation time does a full-time employee at Tandem Robotics get each year?")
    assert app.text_input(key="query").value.startswith("How much vacation")
    assert "passages searched" in page(app)


@pytest.mark.parametrize("method", ["Best match", "Hybrid", "Meaning only", "Exact words only"])
def test_every_method_answers_and_lists_passages(app, method):
    app.selectbox[0].set_value(method)
    body = page(ask(app, "How many vacation days do staff receive?"))
    reply = re.search(r'<div class="reply">(.*?)</div>', body).group(1)
    assert "25 vacation days" in reply and "Acme_Leave.docx" in body


def test_answer_toggle_filter_and_unanswerable(app):
    body = page(ask(app, "Who designed the logo?"))
    assert "I couldn't find this in your documents." in html.unescape(body)
    assert "closest passages" in body
    app.toggle[0].set_value(False).run()
    assert 'class="bq answer' not in page(app)
    app.multiselect[0].set_value([list(app.session_state["engine"].docs)[1]]).run()
    body = page(app)
    assert "Acme_Security.docx" in body and "Acme_Leave.docx" not in body


def test_keyword_search_without_matches_explains_itself(app):
    app.selectbox[0].set_value("Exact words only")
    ask(app, "zzz qqq")
    assert "No passages contain these words" in app.info[0].value


def test_question_survives_switching_views(app):
    ask(app, "vacation days")
    show(app, "Library")
    show(app, "Search")
    assert app.text_input(key="query").value == "vacation days"


def test_unrelated_reruns_do_not_search_again(app):
    ask(app, "vacation days")
    before = len(calls)
    app.run()
    assert len(calls) == before
    upload(app, ("New.docx", docx("Pets", "Dogs are allowed on Fridays.")))
    show(app, "Search")
    assert len(calls) > before


def test_hostile_text_is_shown_literally(app):
    name = "<b>x</b>_*a*.docx"
    upload(app, (name, docx("<script>1</script>", "Parking costs $5 or $2. ![p](https://e.test/p) <img src=x>")))
    body = page(ask(app, "parking costs"))
    assert "&lt;img src=x&gt;" in body and "&lt;script&gt;" in body
    assert "&lt;b&gt;x&lt;/b&gt;_*a*.docx" in body
    assert "<img" not in body and "<script" not in body
    assert not any("e.test" in m.value for m in app.markdown)


def test_upload_reports_each_file_and_stays_in_its_session(app):
    body = page(upload(app, ("New.docx", docx("Pets", "Dogs are allowed on Fridays.")),
                       ("copy.docx", SAMPLES[0][1]), ("broken.docx", b"not a document")))
    assert "New.docx" not in body and "Already in the library" in body and "Could not be read" in body
    assert documents(app) == "3"
    assert documents(open_app()) == "0"


def test_upload_limits(app, monkeypatch):
    upload(app, *[(f"{i}.docx", b"x") for i in range(26)])
    assert "at most 25 files" in app.error[0].value
    monkeypatch.setattr(src.engine.SearchEngine, "clone", crowded_clone(src.engine.SearchEngine.clone))
    upload(app, ("New.docx", docx("Pets", "Dogs are allowed on Fridays.")))
    assert "20,000 passages" in page(app) and documents(app) == "2"


def crowded_clone(clone):
    def wrapped(self):
        other = clone(self)
        other.add_documents = lambda files, progress: other.chunks.extend(other.chunks[:1] * 20_000) or []
        return other
    return wrapped


def test_clear_then_reset(app):
    show(app, "Library")
    click(app, "Yes, clear it")
    assert documents(app) == "0"
    click(app, "Load the sample documents")
    assert documents(app) == "2"


READ_TEXT = Path.read_text


@pytest.mark.parametrize("content", [
    "{", "{}", json.dumps({"qa": None, "abstention": None, "retrieval": {"Hybrid + reranker": {"hit@1": 0.5}}}),
    json.dumps({"retrieval": {"Vector + reranker": {"hit@1": 0.9, "new_metric": 1}}, "qa": {"accuracy": 0.7}})])
def test_benchmark_tab_survives_missing_results(app, monkeypatch, content):
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k:
                        content if self.name == "results.json" else READ_TEXT(self, *a, **k))
    show(app, "Benchmark")
    assert not app.exception

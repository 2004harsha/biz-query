"""Runs the hosted answer client against a real local HTTP server that speaks the same protocol."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src.hosted import HostedError, HostedGenerator
from src.llm_handler import NOT_FOUND_TEXT, answer_question
from tests.test_bizquery import engine  # noqa: F401


@pytest.fixture
def service():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            server.seen = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            server.auth = self.headers["Authorization"]
            self.send_response(server.status)
            self.end_headers()
            for piece in server.pieces:
                self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': piece}}]})}\n\n".encode())
            self.wfile.write(b'data: {"choices": []}\n\ndata: [DONE]\n\n')

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.status, server.pieces = 200, ["Staff receive ", "24 days."]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    server.client = HostedGenerator(" test-key ", f"http://127.0.0.1:{server.server_port}/")
    yield server
    server.shutdown()
    server.server_close()


def ask(engine, service, seen=None):
    q = "How many vacation days do staff receive?"
    return answer_question(q, engine.search(q)[0], engine.reranker, service.client, on_text=(seen or []).append)


def test_streams_an_answer(engine, service):
    seen = ["start"]
    answer = ask(engine, service, seen)
    assert answer.text == "Staff receive 24 days." and answer.method == "generated"
    assert seen[1:] == ["Staff receive", "Staff receive 24 days."]
    assert service.auth == "Bearer test-key" and "24 days" in service.seen["messages"][1]["content"]


def test_not_found_is_hidden_and_reported(engine, service):
    service.pieces, seen = ["NOT", "_FOUND"], ["start"]
    answer = ask(engine, service, seen)
    assert not answer.found and answer.text == NOT_FOUND_TEXT and seen == ["start"]


@pytest.mark.parametrize("status, words", [(401, "API key"), (429, "limit"), (500, "500")])
def test_errors_are_readable(engine, service, status, words):
    service.status = status
    with pytest.raises(HostedError, match=words):
        ask(engine, service)


def test_unreachable_service(engine):
    client = HostedGenerator("k", "http://127.0.0.1:9")
    with pytest.raises(HostedError, match="reached"):
        client.generate(["text"], "question")

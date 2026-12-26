"""Answers from an OpenAI-compatible service (Groq by default), for hosts too small to run the chat model."""
from __future__ import annotations

import json
from typing import Callable

import requests

from .llm_handler import NOT_FOUND, SYSTEM, style_for

BASE_URL = "https://api.groq.com/openai/v1"
MODEL = "openai/gpt-oss-20b"


class HostedError(RuntimeError):
    """The service could not answer; the message is safe to show to a visitor."""


class HostedGenerator:
    def __init__(self, api_key: str, base_url: str = BASE_URL, model: str = MODEL):
        self.api_key, self.url, self.model = api_key.strip(), base_url.rstrip("/") + "/chat/completions", model

    def answerable(self, passages: list[str], question: str) -> float:
        return float("inf")  # decided in the same request, by replying NOT_FOUND

    def generate(self, passages: list[str], question: str, on_text: Callable[[str], None] | None = None) -> str:
        body = {
            "model": self.model, "stream": True, "temperature": 0, "max_completion_tokens": 1500,
            "messages": [
                {"role": "system", "content": f"{SYSTEM}\n- If the passages do not contain the answer, reply only {NOT_FOUND}. "
                                              "Being about a related topic is not enough."},
                {"role": "user", "content": "Passages:\n\n" + "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
                                            + f"\n\nQuestion: {question[:500]}\n\n{style_for(question)}"}]}
        if "gpt-oss" in self.model:
            body["reasoning_effort"] = "low"
        text = ""
        try:
            with requests.post(self.url, json=body, stream=True, timeout=(10, 60),
                               headers={"Authorization": f"Bearer {self.api_key}"}) as reply:
                if reply.status_code in (401, 403):
                    raise HostedError("The answer service rejected the API key.")
                if reply.status_code == 429:
                    raise HostedError("The free answer limit has been reached for now.")
                if not reply.ok:
                    raise HostedError(f"The answer service returned an error ({reply.status_code}).")
                for line in reply.iter_lines():
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    choices = json.loads(data).get("choices") or [{}]
                    piece = (choices[0].get("delta") or {}).get("content")
                    if piece:
                        text += piece
                        if on_text and not NOT_FOUND.startswith(text.strip()[:len(NOT_FOUND)]):
                            on_text(text)
        except (requests.RequestException, ValueError) as exc:
            raise HostedError("The answer service could not be reached.") from exc
        if not text.strip():
            raise HostedError("The answer service returned an empty reply.")
        return text.strip()

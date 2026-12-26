"""Question answering: a local chat model writes the reply from retrieved passages only."""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Callable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from .bm25 import tokenize
from .chunker import split_sentences
from .engine import Hit

QA_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CONTEXT_PASSAGES = 6
MAX_CONTEXT_TOKENS = 2600
# Used only when no chat model is loaded (quote-only mode). Set on dev questions.
MIN_RELEVANCE = 2.5
MIN_ANSWERABLE = -4.0  # Yes-minus-No logit. On dev, unanswerable questions scored below -7 and 98% of others above -4
NOT_FOUND = "NOT_FOUND"  # marker a hosted model replies with
NOT_FOUND_TEXT = "I couldn't find this in your documents."

SYSTEM = """You are a helpful assistant that answers questions about the user's documents, using only the passages given.
- Write natural, complete sentences rather than headings, contact details or raw lines.
- Copy names, numbers, dates and amounts exactly as they are spelled.
- Each passage starts with its document and section. Use only passages about the person or company asked about.
- State only what the passages say. Never use outside knowledge, guess, or add details, opinions or motives."""
BROAD = re.compile(r"\b(who (is|are|was)|tell me|about|summar\w*|describe|overview|explain|introduce|background|profile"
                   r"|what (is|are) (this|these|the document))\b", re.I)
CHECK = ("Do the passages above contain the information needed to answer the question? Being about a related topic is "
         "not enough. Reply with one word, Yes or No.")
SHORT_STYLE = "Answer in one or two complete sentences."
BROAD_STYLE = ("Answer with one paragraph of three to five complete sentences about exactly what the question asks, combining "
               "the relevant facts from the passages and leaving out unrelated ones. Keep every job title, "
               "degree, name and number exactly as written: a B.E. or B.Tech is a bachelor's degree. "
               "Do not add praise, opinions or anything the passages do not state.")
PERSON = re.compile(r"\b(who (is|are|was)|introduce|profile|background|summar\w*|resume|cv)\b", re.I)
PERSON_STYLE = " If the subject is a person, cover their current role, education, main work and skills."


def style_for(question: str) -> str:
    """Short questions get a sentence; broad ones get a paragraph."""
    if not BROAD.search(question):
        return SHORT_STYLE
    return BROAD_STYLE + (PERSON_STYLE if PERSON.search(question) else "")


@dataclass
class Answer:
    text: str
    found: bool
    quote: str = ""
    source: Hit | None = None
    method: str = "none"  # generated | quoted | none


def best_device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class Generator:
    def __init__(self, model_name: str = QA_MODEL, device: str | None = None):
        self.device = device or best_device()
        dtype = torch.bfloat16  # the format it was trained in; about 3 GB of memory
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(self.device).eval()
        self._read = None

    def _prompt(self, passages: list[str], question: str, task: str) -> str:
        parts, room = [], MAX_CONTEXT_TOKENS
        for i, text in enumerate(passages, 1):
            ids = self.tokenizer.encode(text, add_special_tokens=False)[:room]
            if not ids:
                break
            room -= len(ids)
            parts.append(f"[{i}] {self.tokenizer.decode(ids)}")
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "Passages:\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {question[:500]}\n\n{task}"}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def answerable(self, passages: list[str], question: str) -> float:
        """How strongly the model prefers Yes over No when asked if the passages hold the answer."""
        inputs = self.tokenizer(self._prompt(passages, question, CHECK), return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model(**inputs, logits_to_keep=1, use_cache=True)
        self._read = (inputs["input_ids"][0], out.past_key_values)  # generate() continues from here
        logits = out.logits[0, -1]
        yes, no = (self.tokenizer.encode(word, add_special_tokens=False)[0] for word in ("Yes", "No"))
        return float(logits[yes] - logits[no])

    def _reuse(self, ids):
        """Cached work for the part of the prompt already read by answerable()."""
        if self._read is None:
            return None
        (seen, cache), self._read = self._read, None
        n = min(len(seen), len(ids) - 1)
        same = (seen[:n] == ids[:n]).int().cumprod(0).sum().item()
        if same == 0:
            return None
        if same < len(seen):
            cache.crop(same - len(seen))  # negative: drop that many tokens from the end
        return cache

    def generate(self, passages: list[str], question: str, on_text: Callable[[str], None] | None = None) -> str:
        inputs = self.tokenizer(self._prompt(passages, question, style_for(question)), return_tensors="pt").to(self.device)
        options = dict(**inputs, past_key_values=self._reuse(inputs["input_ids"][0]), max_new_tokens=280, do_sample=False,
                       repetition_penalty=1.0,  # the model's default 1.1 garbles names and numbers copied from the text
                       temperature=None, top_p=None, top_k=None,
                       pad_token_id=self.tokenizer.eos_token_id)
        if on_text is None:
            with torch.inference_mode():
                out = self.model.generate(**options)
            return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        streamer, failure = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True), []

        def work():
            try:
                with torch.inference_mode():
                    self.model.generate(**options, streamer=streamer)
            except Exception as exc:
                failure.append(exc)
                streamer.end()

        thread, text = threading.Thread(target=work, daemon=True), ""
        thread.start()
        try:
            for piece in streamer:
                text += piece
                on_text(text)
        finally:
            thread.join()  # an interrupted page must not leave a second generation running
        if failure:
            raise failure[0]
        return text.strip()


def clean(text: str) -> str:
    """Plain text: drop Markdown emphasis, headings and passage references such as [2]."""
    text = re.sub(r"\*\*|__|`|^#+\s*", "", text, flags=re.M)
    text = re.sub(r"\s*\[\d+\](?:\s*,?\s*\[\d+\])*", "", text)
    return re.sub(r"^\s*[*-]\s+", "• ", text, flags=re.M).strip()


def repair_numbers(text: str, context: str) -> str:
    """The model sometimes writes "8. 61" for 8.61. Rejoin it when the passages contain the joined number."""
    known = set(re.findall(r"\d+(?:[.,]\d+)+", context))
    return re.sub(r"\d+(?:[.,] ?\d+)+", lambda m: j if (j := m.group().replace(" ", "")) in known else m.group(), text)


def _numbers(text: str) -> set[str]:
    text = re.sub(r"^\s*\d+[.)]\s", "", text, flags=re.M)  # list numbering is not a claim
    return {n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


def is_grounded(answer: str, context: str) -> bool:
    """Every number in the answer must occur in the passages: invented figures do the most damage."""
    return bool(answer.strip()) and _numbers(answer) <= _numbers(context)


def rank_sentences(question: str, hits: list[Hit], reranker) -> list[tuple[float, Hit, str]]:
    pairs = [(hit, s) for hit in hits for s in split_sentences(hit.chunk.text)]
    scores = reranker.score(question, [f"{h.chunk.title} - {h.chunk.section}: {s}" for h, s in pairs])
    return [(float(scores[i]), *pairs[i]) for i in scores.argsort()[::-1]]


def cite(answer: str, hits: list[Hit], reranker) -> tuple[Hit, str]:
    """The sentence that best supports what was written."""
    if len(answer.split()) <= 30:
        _, hit, quote = rank_sentences(answer, hits, reranker)[0]
        return hit, quote
    # A long answer draws on several passages: take the one it shares most words with.
    words = set(tokenize(answer))
    shared = lambda text: len(words & set(tokenize(text)))
    hit = max(hits, key=lambda h: shared(h.chunk.text))
    return hit, max(split_sentences(hit.chunk.text), key=shared)


def answer_question(question: str, hits: list[Hit], reranker, generator: Generator | None = None,
                    min_relevance: float = MIN_RELEVANCE, on_text: Callable[[str], None] | None = None) -> Answer:
    if not hits:
        return Answer(NOT_FOUND_TEXT, found=False)
    if generator is not None:
        top = hits[:CONTEXT_PASSAGES]
        passages = [h.chunk.indexed_text for h in top]
        if generator.answerable(passages, question) < MIN_ANSWERABLE:
            return Answer(NOT_FOUND_TEXT, found=False)
        context = question + " " + " ".join(passages)

        def tidy(raw):
            return repair_numbers(clean(raw), context)

        raw = generator.generate(passages, question, on_text and (lambda raw: on_text(tidy(raw))))
        if raw.strip().startswith(NOT_FOUND):
            return Answer(NOT_FOUND_TEXT, found=False)
        text = tidy(raw)
        # Drop any sentence holding a number the passages do not contain, and keep the rest.
        if not is_grounded(text, context):
            text = " ".join(s for s in split_sentences(text) if is_grounded(s, context))
        if text:
            hit, quote = cite(text, top, reranker)
            return Answer(text, True, quote, hit, "generated")
    ranked = rank_sentences(question, hits[:3], reranker)
    if not ranked or ranked[0][0] < min_relevance:
        return Answer(NOT_FOUND_TEXT, found=False)
    _, hit, quote = ranked[0]
    return Answer(quote, True, quote, hit, "quoted")

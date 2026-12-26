"""Benchmark the original pipeline against each retrieval stage. Writes eval/results.json.

    python eval/benchmark.py                # reported numbers (test questions)
    python eval/benchmark.py --split dev    # for tuning; prints only
    python eval/benchmark.py --limit 8      # quick check on a few questions; prints only
"""
import argparse
import json
import multiprocessing as mp
import platform
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.legacy import LEGACY_MODEL, LegacyGenerator, LegacySearch, extract_text, legacy_answer  # noqa: E402
from src.embeddings import Embedder, Reranker  # noqa: E402
from src.engine import SearchEngine, read_folder  # noqa: E402
from src.llm_handler import CONTEXT_PASSAGES, MIN_ANSWERABLE, QA_MODEL, Generator, answer_question  # noqa: E402

K = 10
WORKERS = 4        # retrieval ranks and the baseline, on CPU; latency is always timed alone, before workers start
LATENCY_SAMPLE = 60
METHODS = [("BM25 only", "bm25"), ("Vector only", "vector"), ("Hybrid (BM25 + vector)", "hybrid"),
           ("Vector + reranker", "vector_rerank"), ("Hybrid + reranker", "rerank")]


def squash(text):
    return re.sub(r"\s+", " ", text).lower()


def contains(answer, text):
    """Find the value anywhere in a sentence, as a whole token: '20' is not in '120', '20.5', '20%' or '$20 million'."""
    scale = "" if re.search(r"[a-z]", answer.lower()) else r"|\s*%|\s+(?:thousand|million|billion)\b"
    return re.search(rf"(?<![\w$.,]){re.escape(answer.lower())}(?!\w|[.,]\d{scale})", squash(text)) is not None


def rank_of(results, q):
    """Rank of the first passage from the right document that holds the evidence sentence."""
    for rank, (name, text) in enumerate(results, 1):
        if name == q["document"] and squash(q["evidence"]) in squash(text):
            return rank
    return None


def retrieval_metrics(ranks):
    return {"hit@1": np.mean([r == 1 for r in ranks]), "hit@5": np.mean([bool(r) and r <= 5 for r in ranks]),
            "mrr@10": np.mean([1 / r if r else 0 for r in ranks])}


def latency(ms):
    return {"p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95))}


def build(index_dir):
    """Both systems over the same files; workers reload the saved index instead of re-embedding."""
    files = read_folder(ROOT / "data/sample_docs")
    engine = SearchEngine(Embedder(), Reranker())
    start = time.perf_counter()
    if not engine.load(index_dir):
        engine.add_documents(files)
        engine.save(index_dir)
    seconds = time.perf_counter() - start
    return engine, LegacySearch(Embedder(LEGACY_MODEL), [(n, extract_text(n, d)) for n, d in files]), seconds


def named(engine, hits):
    return [(engine.docs[h.chunk.doc_id]["name"], h.chunk.text) for h in hits]


def score_baseline(args):
    """CPU worker: retrieval ranks for every method, and the original pipeline's answers."""
    index_dir, questions = args
    torch.set_num_threads(2)
    engine, legacy, _ = build(index_dir)
    gen, rows = LegacyGenerator(), []
    for q in questions:
        old = legacy.search(q["question"], K)
        ranks = {"Original pipeline": rank_of(old, q),
                 **{label: rank_of(named(engine, engine.search(q["question"], K, mode)[0]), q) for label, mode in METHODS}}
        rows.append({"ranks": ranks, "old_ok": contains(q["answer"], legacy_answer(gen, [t for _, t in old[:5]], q["question"]))})
    return rows


class GatedGenerator(Generator):
    """Remembers the last gate score, so it is not computed twice."""
    gate = None

    def answerable(self, passages, question):
        self.gate = super().answerable(passages, question)
        return self.gate


def score_answers(engine, gen, questions):
    """The current pipeline, one question at a time because the GPU is a single shared device."""
    rows, start = [], time.perf_counter()
    for i, q in enumerate(questions, 1):
        gen.gate = None
        a = answer_question(q["question"], engine.search(q["question"], CONTEXT_PASSAGES)[0], engine.reranker, gen)
        row = {"answerable": bool(q["answer"]), "gate": gen.gate, "found": a.found, "text": a.text}
        if q["answer"]:
            row["ok"] = a.found and contains(q["answer"], a.text)
            row["cited"] = (a.found and engine.docs[a.source.chunk.doc_id]["name"] == q["document"]
                            and squash(q["evidence"]) in squash(a.quote))
        rows.append(row)
        if i % 50 == 0 or i == len(questions):
            print(f"answered {i}/{len(questions)} in {time.perf_counter() - start:.0f} s", file=sys.stderr, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["test", "dev"], default="test")
    parser.add_argument("--limit", type=int, help="use about N evenly spaced questions; results are not saved")
    args = parser.parse_args()
    split = args.split
    questions = [q for q in json.loads((ROOT / "eval/questions.json").read_text()) if q["split"] == split]
    if args.limit:
        if args.limit < 2:
            parser.error("--limit must be at least 2")
        yes, no = [q for q in questions if q["answer"]], [q for q in questions if not q["answer"]]
        n_no = max(1, args.limit // 4)
        spread = lambda items, n: [items[i * len(items) // n] for i in range(min(n, len(items)))]
        questions = spread(yes, args.limit - n_no) + spread(no, n_no)
    answerable = [q for q in questions if q["answer"]]

    with tempfile.TemporaryDirectory() as index_dir:
        engine, legacy, index_s = build(index_dir)

        # Latency first, with nothing else running.
        def timed(run):
            run(answerable[0]["question"])  # warm up
            ms = []
            for q in answerable[::max(1, len(answerable) // LATENCY_SAMPLE)]:
                start = time.perf_counter()
                run(q["question"])
                ms.append((time.perf_counter() - start) * 1000)
            return latency(ms)

        speed = {"Original pipeline": timed(lambda x: legacy.search(x, K))}
        speed |= {label: timed(lambda x, m=mode: engine.search(x, K, m)) for label, mode in METHODS}
        gen, first_word = GatedGenerator(), []

        def ask(question):
            start, seen = time.perf_counter(), []

            def on_text(text):
                if text.strip() and not seen:
                    seen.append((time.perf_counter() - start) * 1000)
            answer_question(question, engine.search(question, CONTEXT_PASSAGES)[0], engine.reranker, gen, on_text=on_text)
            first_word.append(seen[0] if seen else None)

        qa_speed = timed(ask)
        shown = [ms for ms in first_word[1:] if ms is not None]  # without the warm-up; declined questions show no words
        if shown:
            qa_speed |= {f"first_word_{key}": value for key, value in latency(shown).items()}
        print("latency timed", file=sys.stderr, flush=True)

        with mp.get_context("spawn").Pool(WORKERS) as pool:
            shares = [(index_dir, answerable[i::WORKERS]) for i in range(WORKERS)]
            pending = pool.map_async(score_baseline, shares)
            rows = score_answers(engine, gen, questions)
            parts = pending.get()
    baseline = [r for part in parts for r in part]
    yes, no = [r for r in rows if r["answerable"]], [r for r in rows if not r["answerable"]]
    mean = lambda key, source=yes: float(np.mean([r[key] for r in source]))
    gates = {label: [round(r["gate"], 2) for r in group if r["gate"] is not None]
             for label, group in (("answerable", yes), ("unanswerable", no))}

    # Share of text each pipeline's embedding model never sees.
    def lost(embedder, texts):
        limit, sizes = embedder.model.max_seq_length - 2, [embedder.count_tokens(t) for t in texts]
        return sum(max(0, n - limit) for n in sizes) / sum(sizes)

    result = {
        "date": time.strftime("%Y-%m-%d"), "machine": f"{platform.system()} {platform.machine()}, search on CPU, answers on {gen.device.upper()}",
        "embedding_model": engine.embedder.name, "documents": len(engine.docs), "chunks": len(engine.chunks),
        "words": sum(d["words"] for d in engine.docs.values()),
        "test_questions": len(yes), "test_unanswerable": len(no),
        "index_seconds": index_s, "docs_per_second": len(engine.docs) / index_s,
        "retrieval": {label: {**{k: float(v) for k, v in retrieval_metrics([r["ranks"][label] for r in baseline]).items()},
                              **speed[label]} for label in speed},
        "abstention": {"threshold_in_use": MIN_ANSWERABLE, "unanswerable_rejected": 1 - mean("found", no),
                       "answerable_kept": mean("found")},
        "text_lost_to_truncation": {"original": lost(Embedder(LEGACY_MODEL), [c for _, c in legacy.items]),
                                    "current": lost(engine.embedder, [c.indexed_text for c in engine.chunks])},
        "qa_model": QA_MODEL, "answer_device": gen.device,
        "qa": {"original_accuracy": mean("old_ok", baseline), "accuracy": mean("ok"), "citation_accuracy": mean("cited"),
               "answered": mean("found"),
               # Every answer given counts, including those to questions that should have been declined.
               "precision_when_answered": sum(r["ok"] for r in yes) / max(sum(r["found"] for r in yes + no), 1), **qa_speed}}
    print(json.dumps(result, indent=1))
    for label, values in gates.items():
        print(f"gate scores, {label}:", *sorted(values))
    for q, r in zip(questions, rows):
        if r["answerable"] and not r["ok"]:
            print("MISS", " | ".join((q["question"], q["answer"], r["text"])))
        elif not r["answerable"] and r["found"]:
            print("NOT DECLINED", " | ".join((q["question"], r["text"])))
    if split == "test" and not args.limit:
        result["abstention"]["gate_scores"] = gates
        (ROOT / "eval/results.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

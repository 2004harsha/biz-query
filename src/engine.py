"""Document library plus hybrid retrieval: FAISS + BM25 -> rank fusion -> cross-encoder."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np

from .bm25 import BM25
from .chunker import Chunk, chunk_blocks
from .document_processor import SUPPORTED, parse_document

INDEX_VERSION = 2    # raise when parsing or chunking changes, so saved indexes are rebuilt
CANDIDATES = 30     # taken from each retriever
RERANK_DEPTH = 20   # fused candidates scored by the cross-encoder
RRF_K = 60
BM25_WEIGHT = 0.3   # chosen on dev: equal weight pushed good semantic matches out of the pool
MODES = ("rerank", "vector_rerank", "hybrid", "vector", "bm25")


@dataclass
class Hit:
    chunk: Chunk
    score: float


def title_from_name(name: str) -> str:
    return Path(name).stem.replace("_", " ").replace("-", " ").strip()


class SearchEngine:
    def __init__(self, embedder, reranker=None):
        self.embedder, self.reranker = embedder, reranker
        self.docs: dict[str, dict] = {}
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None
        self._refresh()

    # ---- library -------------------------------------------------------
    def _refresh(self):
        self.index = None
        if self.chunks:
            self.index = faiss.IndexFlatIP(self.vectors.shape[1])  # exact cosine on unit vectors
            self.index.add(self.vectors)
        self.bm25 = BM25([c.indexed_text for c in self.chunks])

    def add_documents(self, files: list[tuple[str, bytes]], progress=None) -> list[dict]:
        """Index files, skipping content already present. One bad file never blocks the rest."""
        report, new_chunks, new_docs = [], [], {}
        for i, (name, data) in enumerate(files):
            doc_id = hashlib.sha256(data).hexdigest()[:16]
            entry = {"name": name, "status": "indexed", "chunks": 0}
            if doc_id in self.docs or doc_id in new_docs:
                entry["status"] = "duplicate"
            else:
                try:
                    blocks = parse_document(name, data)
                    chunks = chunk_blocks(doc_id, title_from_name(name), blocks, self.embedder.count_tokens)
                    if not chunks:
                        entry["status"] = "no text found (scanned document?)"
                    else:
                        entry["chunks"] = len(chunks)
                        new_chunks.extend(chunks)
                        new_docs[doc_id] = {
                            "name": name, "type": Path(name).suffix[1:].upper(), "chunks": len(chunks),
                            "words": sum(len(b.text.split()) for b in blocks),
                            "pages": max((b.page or 0 for b in blocks), default=0) or None}
                except Exception as exc:  # parsers raise many types on corrupt files
                    entry["status"] = f"failed: {exc or type(exc).__name__}"
            report.append(entry)
            if progress:
                progress((i + 1) / len(files), name)
        if new_chunks:
            vectors = self.embedder.embed([c.indexed_text for c in new_chunks])
            # Commit only now: an interrupted upload (Streamlit rerun) must leave the library untouched.
            self.docs = {**self.docs, **new_docs}
            self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
            self.chunks.extend(new_chunks)
            self._refresh()
        return report

    def remove_document(self, doc_id: str):
        self.docs.pop(doc_id, None)
        keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else None
        self._refresh()

    def clone(self) -> "SearchEngine":
        """Cheap copy, so each visitor's uploads stay private to their session."""
        other = copy.copy(self)
        other.docs, other.chunks = dict(self.docs), list(self.chunks)
        return other  # add/remove rebind vectors and indexes, never mutate them

    # ---- persistence ---------------------------------------------------
    def save(self, folder: str | Path):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        vectors = self.vectors if self.vectors is not None else np.zeros((0, 1), "float32")
        # One file holds everything, swapped in atomically, so text and vectors cannot drift apart.
        meta = json.dumps({"model": self.embedder.name, "version": INDEX_VERSION, "docs": self.docs, "chunks": [asdict(c) for c in self.chunks]})
        tmp = folder / "library.tmp.npz"
        np.savez_compressed(tmp, vectors=vectors, meta=np.array(meta))
        os.replace(tmp, folder / "library.npz")

    def load(self, folder: str | Path) -> bool:
        path = Path(folder) / "library.npz"
        if not path.exists():
            return False
        with np.load(path, allow_pickle=False) as saved:
            meta = json.loads(str(saved["meta"]))
            if (meta.get("model"), meta.get("version")) != (self.embedder.name, INDEX_VERSION):
                return False  # built by another model or an older parser
            self.vectors = saved["vectors"] if meta["chunks"] else None
        self.docs = meta["docs"]
        self.chunks = [Chunk(**c) for c in meta["chunks"]]
        self._refresh()
        return True

    # ---- retrieval -----------------------------------------------------
    def search(self, query: str, k: int = 5, mode: str = "rerank",
               doc_ids: set[str] | None = None) -> tuple[list[Hit], dict]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        timings, start = {}, time.perf_counter()
        if not self.chunks or not query.strip():
            return [], {"total_ms": 0.0}
        allowed = None
        if doc_ids:
            allowed = np.array([i for i, c in enumerate(self.chunks) if c.doc_id in doc_ids], dtype="int64")
            if not len(allowed):
                return [], {"total_ms": 0.0}

        def lap(name, since):
            now = time.perf_counter()
            timings[name] = (now - since) * 1000
            return now

        t, runs = start, []
        n = min(max(CANDIDATES, k), len(self.chunks))
        if mode != "bm25":
            vector = self.embedder.embed_query(query)
            t = lap("embed_ms", t)
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(allowed)) if allowed is not None else None
            sims, ids = self.index.search(vector, n, params=params)
            runs.append((1.0, [(int(i), float(s)) for i, s in zip(ids[0], sims[0]) if i >= 0]))
            t = lap("faiss_ms", t)
        if mode not in ("vector", "vector_rerank"):
            scores = self.bm25.scores(query)
            if allowed is not None:
                mask = np.zeros(len(scores), bool)
                mask[allowed] = True
                scores = np.where(mask, scores, 0)
            order = np.argsort(-scores, kind="stable")[:n]
            runs.append((BM25_WEIGHT, [(int(i), float(scores[i])) for i in order if scores[i] > 0]))
            t = lap("bm25_ms", t)

        if len(runs) == 1:
            ranked = runs[0][1]
        else:
            fused: dict[int, float] = {}
            for weight, run in runs:
                for rank, (i, _) in enumerate(run, 1):
                    fused[i] = fused.get(i, 0) + weight / (RRF_K + rank)
            ranked = sorted(fused.items(), key=lambda x: -x[1])
        if mode in ("rerank", "vector_rerank") and self.reranker is not None:
            pool = [i for i, _ in ranked[:max(RERANK_DEPTH, k)]]
            logits = self.reranker.score(query, [self.chunks[i].indexed_text for i in pool])
            ranked = sorted(zip(pool, map(float, logits)), key=lambda x: -x[1])
            lap("rerank_ms", t)
        timings["total_ms"] = (time.perf_counter() - start) * 1000
        return [Hit(self.chunks[i], s) for i, s in ranked[:k]], timings


def read_folder(folder: str | Path) -> list[tuple[str, bytes]]:
    return [(p.name, p.read_bytes()) for p in sorted(Path(folder).iterdir()) if p.suffix.lower() in SUPPORTED]

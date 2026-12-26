"""Small BM25 index. Catches exact terms (names, codes, amounts) that embeddings blur."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

_STOP = set("a an and are as at be by for from how in is it its of on or that the this to was what when "
            "which who will with do does did can much many".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        docs = [Counter(tokenize(t)) for t in texts]
        lengths = np.array([sum(d.values()) for d in docs], dtype=float)
        norm = k1 * (1 - b + b * lengths / (lengths.mean() or 1)) if len(docs) else lengths
        postings = defaultdict(list)
        for i, doc in enumerate(docs):
            for term, tf in doc.items():
                postings[term].append((i, tf))
        self.size = len(docs)
        self.postings = {}
        for term, entries in postings.items():
            idx = np.array([i for i, _ in entries])
            tf = np.array([f for _, f in entries], dtype=float)
            idf = math.log(1 + (len(docs) - len(idx) + 0.5) / (len(idx) + 0.5))
            self.postings[term] = (idx, idf * tf * (k1 + 1) / (tf + norm[idx]))

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.size)
        for term in set(tokenize(query)):
            if term in self.postings:
                idx, weights = self.postings[term]
                out[idx] += weights
        return out

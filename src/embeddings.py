"""Hugging Face models: bi-encoder for recall, cross-encoder for precision."""
from __future__ import annotations

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # BGE was trained with this
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"


class Embedder:
    def __init__(self, model_name: str = EMBED_MODEL, device: str = "cpu"):
        self.name = model_name
        self.model = SentenceTransformer(model_name, device=device)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, batch_size=64, convert_to_numpy=True,
                                    normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([QUERY_PREFIX + query if "bge" in self.name else query])

    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenizer.encode(text, add_special_tokens=False, verbose=False))


class Reranker:
    def __init__(self, model_name: str = RERANK_MODEL, device: str = "cpu"):
        self.model = CrossEncoder(model_name, device=device, max_length=320)

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        """Raw relevance logits (roughly -11 to +11)."""
        if not passages:
            return np.zeros(0)
        return np.asarray(self.model.predict([(query, p) for p in passages], batch_size=32,
                                             activation_fn=torch.nn.Identity(), show_progress_bar=False))

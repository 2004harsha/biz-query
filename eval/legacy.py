"""The project's original pipeline, kept only as the benchmark baseline."""
import io

import pdfplumber
import torch  # noqa: F401  must load before faiss on macOS
import faiss
from docx import Document
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

LEGACY_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def extract_text(name, data):
    """Original extraction, unchanged, so the baseline is not affected by the new parser."""
    if name.lower().endswith(".pdf"):
        text = ""
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text
    return "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs if p.text.strip() != "")


def chunk_text(text, chunk_size=500, overlap=50):
    words, chunks, start = text.split(), [], 0
    while start < len(words):
        chunks.append(" ".join(words[start:start + chunk_size]))
        start += chunk_size - overlap
    return chunks


class LegacySearch:
    def __init__(self, embedder, docs):  # docs: [(name, text)]
        self.model = embedder.model
        self.items = [(name, c) for name, text in docs for c in chunk_text(text)]
        vectors = self.model.encode([c for _, c in self.items], convert_to_numpy=True)
        self.index = faiss.IndexFlatL2(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query, k):
        _, ids = self.index.search(self.model.encode([query], convert_to_numpy=True), k)
        return [self.items[i] for i in ids[0]]


class LegacyGenerator:
    def __init__(self, model_name="google/flan-t5-base"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).eval()


def legacy_answer(generator, chunks, question):
    """Original prompt, including its 1,500-character context cut."""
    context = "\n\n".join(chunks)[:1500]
    inputs = generator.tokenizer(f"Context:\n{context}\n\nQuestion: {question}\nAnswer:", return_tensors="pt")
    out = generator.model.generate(**inputs, max_new_tokens=128, do_sample=False)
    return generator.tokenizer.decode(out[0], skip_special_tokens=True).strip()

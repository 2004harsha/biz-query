"""Download the models and build the sample index ahead of time (used by the Dockerfile)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.embeddings import Embedder, Reranker  # noqa: E402
from src.engine import SearchEngine, read_folder  # noqa: E402
from src.llm_handler import Generator  # noqa: E402

engine = SearchEngine(Embedder(), Reranker())
engine.add_documents(read_folder(ROOT / "data" / "sample_docs"))
engine.save(ROOT / "data" / "index")
Generator()
print(f"Ready: {len(engine.docs)} documents, {len(engine.chunks)} passages")

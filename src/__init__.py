"""Load order for the native libraries, in one place so that any module can be imported first.

On macOS, PyTorch, FAISS and scikit-learn each bring their own OpenMP runtime. The process aborts when a
second one starts unless this flag is set (scikit-learn sets it too, but only once it is imported), and it
crashes if FAISS loads before PyTorch. FAISS stays on one thread, which is plenty at this size.
"""
import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch  # noqa: E402,F401  isort: skip
import faiss  # noqa: E402  isort: skip

faiss.omp_set_num_threads(1)

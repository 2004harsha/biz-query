# BizQuery - https://biz-query.streamlit.app/

Upload PDF or Word documents and ask questions in plain English. BizQuery writes an answer and shows the page and sentence it came from.

- **Finds meaning, not just words.** "Vacation" finds "annual leave".
- **Answers you can check.** Every answer sits beside its highlighted source.
- **Nothing is stored.** Uploads stay in memory for one session and are gone when you refresh.

## Results

360 answerable and 80 unanswerable test questions over 120 generated documents (840 passages), measured on an Apple M4 on 2026-12-26.

| | First version | Now |
|---|---|---|
| Right passage ranked first | 30.8% | **95.3%** |
| Right passage in the top 5 | 63.9% | **98.6%** |
| Correct answers, on answerable questions | 10.8% | **99.2%** |
| Text never seen by the embedding model | 40.6% | **0.0%** |

- **Known weakness:** it says "not found" for only 31.2% of the test questions the documents don't answer. Those questions are close to topics the documents cover, and the small local model often replies with a related but wrong fact. Check the highlighted source.
- Search takes 160 ms at p95. Answers start in 1.4 s and finish in 2.3 s at the median.
- Answer figures are for the local chat model, `Qwen2.5-1.5B-Instruct`. The hosted model has not been benchmarked.

| Search method | Top 1 | Top 5 | MRR@10 | p95 |
|---|---|---|---|---|
| Original pipeline | 30.8% | 63.9% | 0.450 | 3 ms |
| BM25 only | 74.4% | 89.7% | 0.806 | under 1 ms |
| Vector only | 85.3% | 96.7% | 0.905 | 6 ms |
| Hybrid (BM25 + vector) | 85.6% | 93.1% | 0.891 | 6 ms |
| Vector + reranker | 95.3% | 98.6% | 0.968 | 166 ms |
| Hybrid + reranker | 95.3% | 98.6% | 0.969 | 160 ms |

The reranker brings the largest gain of any single step. BM25 adds nothing measurable once the reranker runs on this test set; it stays for exact names and codes, which these questions don't cover.

## How it works

```
Upload    -> parse (pages, headings, tables) -> 160-token chunks with title and section
          -> embeddings in FAISS + BM25 keyword index
Question  -> FAISS + BM25 -> rank fusion -> cross-encoder reranks the best 20
          -> top 6 passages -> can they answer it? -> chat model writes the answer, streamed
          -> sentences with numbers not in the source are removed -> source shown beside it
```

| Part | Model |
|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-12-v2` |
| Answers, on your computer | `Qwen/Qwen2.5-1.5B-Instruct` |
| Answers, on a small server | `openai/gpt-oss-20b` through Groq, when `GROQ_API_KEY` is set |

With Groq, the question and the matching passages are sent to Groq. With the local model, nothing leaves the machine.

## How it was tested

- The documents describe 10 fictional companies with 12 document types each. Every document has nine near-duplicates with different values, so the search must find the right company, not just the right topic.
- Models and settings were chosen on one wording of the questions. Results use a second wording, written separately.
- A passage counts only if it is from the right document and contains the evidence sentence. An answer counts only if it contains the exact value.
- The baseline is this project's original code with its own parser, chunking, models and prompt.

**Limits:** both wordings cover the same documents. The final answer model was added after earlier results on the test questions had been seen, though its settings were chosen on the tuning questions. Generated documents are cleaner than real ones, so expect lower scores on messy files. Scanned PDFs need OCR, which is not included.

## Run it

Python 3.11 is recommended.

```bash
pip install -r requirements.txt
streamlit run app.py
```

On a Mac or Windows computer, the first question downloads a 3 GB chat model. See [DEPLOY.md](DEPLOY.md) for free hosting and for using Groq instead.

```bash
pip install -r requirements-dev.txt
python -m pytest
python eval/benchmark.py
```

## Layout

| Path | Contents |
|---|---|
| `app.py` | Streamlit interface |
| `src/` | Parsing, chunking, search and answers |
| `eval/` | Test questions, baseline, benchmark and results |
| `scripts/` | Sample document generator and Docker warm-up |
| `tests/` | Automated tests |

Developed by Harsha M Purohit.

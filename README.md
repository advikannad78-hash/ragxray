# ragxray

**RAG Retrieval Debugger & Visualizer** — inspect *exactly* why your RAG pipeline missed an answer, compare chunkers × retrievers × chunk sizes side by side, and explore every query in a **zero-CDN interactive HTML debugger**.

![CI](https://img.shields.io/badge/CI-pytest%203.10%20%7C%203.11%20%7C%203.12-22c55e)
![Dependencies](https://img.shields.io/badge/runtime%20deps-zero%20(pure%20Python)-38bdf8)
![License](https://img.shields.io/badge/license-MIT-a78bfa)

---

## Why ragxray?

When a RAG app hallucinates, the bug is usually in **retrieval**, not the LLM. `ragxray` removes the guesswork by turning a corpus + golden Q&A file into:

1. **Standard IR Metrics**: `Recall@K`, `Precision@K`, `MRR`, `NDCG@K` (with duplicate-doc deduplication and graded relevance support), and `Hit Rate@K`.
2. **Automatic Miss Root-Cause Diagnostics** for every failing question:
   - `missing_doc` — expected source document isn't in the corpus.
   - `chunk_boundary_split` — the answer span exists intact in the source doc, but was fractured across chunk edges.
   - `rank_buried` — relevant chunk matches lexically, but landed below `top_k`.
   - `vocab_mismatch` — query wording barely overlaps target document vocabulary (classic cue for dense embeddings or HyDE).
   - `wrong_top_hit` — a distractor outranked the expected doc (or a multi-hop companion doc was crowded out).
3. **Side-by-Side Comparison Matrix**: sweep `fixed`, `sliding`, `sentence`, and `markdown` chunkers × `bm25`, `tfidf`, and `hybrid` (Reciprocal Rank Fusion) retrievers × arbitrary chunk sizes.
4. **Zero-CDN Interactive HTML Debugger**: single self-contained `.html` file with dark/light toggle, clickable SVG heatmap matrix, grouped bar chart, decomposed `BM25 / TF-IDF / RRF` score bars, inline highlighted ground-truth spans, root-cause filter chips, search, and copyable Markdown summary.

---

## Features

- **Pure-Python zero-crash core** — zero mandatory runtime dependencies (works offline and in air-gapped CI).
- **Optional Ollama embedding adapter** — pass `--ollama-model nomic-embed-text` to fuse local dense vectors into `hybrid` RRF ranking.
- **Multi-format corpus ingestion** — recursively ingests `.md`, `.markdown`, `.txt`, `.json` (flattened key paths), and `.py` files with deterministic ordering.
- **4 real chunking strategies**:
  - `fixed`: strict non-overlapping character windows.
  - `sliding`: overlapping windows with smart word-edge snapping.
  - `sentence`: packs full sentences up to `chunk_size` with sentence-level overlap.
  - `markdown`: heading- and code-fence-aware chunking (plus `class`/`def` boundaries for `.py` files) preserving heading breadcrumbs.
- **3 real retrievers**:
  - `bm25`: Okapi BM25 with Lucene-safe non-negative IDF smoothing.
  - `tfidf`: sublinear TF-IDF with L2-normalized cosine similarity.
  - `hybrid`: Reciprocal Rank Fusion (`1 / (rrf_k + rank)`) over BM25 + TF-IDF (+ optional Ollama dense embeddings).

---

## Installation

```bash
git clone https://github.com/advikannad78-hash/ragxray.git
cd ragxray
pip install -e ".[dev]"
```

Requires **Python 3.10+**.

---

## Quickstart

Run the bundled synthetic/illustrative mini technical knowledge base (**Aurora Platform**: 9 fictional docs across `.md`, `.txt`, `.json`, `.py` + 18 synthetic golden Q&A pairs covering easy, multi-hop, boundary-split, vocab-mismatch, and missing-doc cases):

```bash
ragxray demo --output ragxray_demo_out
```

This prints the full 24-config comparison matrix and writes:
- `ragxray_demo_out/ragxray_report.html` — open directly in any browser (zero external requests!).
- `ragxray_demo_out/ragxray_summary.json` — machine-readable benchmark output for CI gates.

---

## CLI Reference

### `ragxray eval` — evaluate one configuration
```bash
ragxray eval \
  --corpus ./examples/corpus \
  --qa ./examples/golden_qa.jsonl \
  --chunker markdown \
  --chunk-size 380 \
  --overlap 80 \
  --retriever hybrid \
  --top-k 5 \
  --html eval_report.html \
  --json eval_report.json
```

### `ragxray compare` — multi-config matrix sweep
```bash
ragxray compare \
  --corpus ./examples/corpus \
  --qa ./examples/golden_qa.jsonl \
  --chunkers fixed,sliding,sentence,markdown \
  --retrievers bm25,tfidf,hybrid \
  --sizes 220,420 \
  --top-k 4 \
  --html compare_debugger.html \
  --json compare_matrix.json
```

### `ragxray inspect` — debug a single ad-hoc query
```bash
ragxray inspect \
  --corpus ./examples/corpus \
  --query "How does Aurora prevent cache stampedes?" \
  --chunker markdown \
  --retriever hybrid \
  --top-k 5
```

### Optional Ollama Dense Fusion
```bash
ragxray eval \
  --corpus ./examples/corpus \
  --qa ./examples/golden_qa.jsonl \
  --retriever hybrid \
  --ollama-model nomic-embed-text \
  --ollama-url http://localhost:11434 \
  --html hybrid_dense.html
```

---

## Golden Q&A Format (JSONL)

```json
{"id":"q01","question":"How long are access tokens valid?","expected_docs":["auth_and_oauth.md"],"expected_spans":["valid for **15 minutes** (900 seconds)"],"category":"easy","difficulty":"easy"}
{"id":"q07","question":"Explain INC-2025-114 and the new backoff cap.","expected_docs":["incident_postmortem_2025.md","retry_middleware.py"],"expected_spans":["DEFAULT_MAX_DELAY_SEC = 300.0"],"category":"multi_hop","difficulty":"hard"}
```

Optional fields: `relevance` (map of `doc_id -> float` for graded NDCG), `category`, `difficulty`, `notes`.

---

## Architecture

```
src/ragxray/
├── models.py        # Typed dataclasses (Document, Chunk, GoldenQuestion, EvalReport, ComparisonMatrix)
├── ingest.py        # Recursive loader for .md / .txt / .json / .py
├── tokenize.py      # Normalization, light stemming, compound-identifier splitting, span matching
├── chunking.py      # fixed, sliding, sentence, markdown chunkers with char & line offsets
├── embeddings.py    # Optional zero-dependency Ollama embedding adapter + cosine similarity
├── retrievers.py    # BM25Retriever, TFIDFRetriever, HybridRRFRetriever
├── metrics.py       # Recall@K, Precision@K, MRR, NDCG@K, Hit Rate@K
├── diagnostics.py   # 5-way miss root-cause classifier + actionable fix hints
├── engine.py        # evaluate_config, compare_configs, inspect_query
├── html_report.py   # Self-contained zero-CDN interactive HTML debugger (SVG charts + filters)
└── cli.py           # argparse CLI: eval, compare, inspect, demo
```

---

## Interactive HTML Debugger Preview

Open `ragxray_report.html` locally to explore:
- **Top KPI strip**: `NDCG@K`, `MRR`, `Recall@K`, `Precision@K`, `Hit Rate@K`, chunk count & average chunk size.
- **Clickable SVG Heatmap**: rows = `(chunker, chunk_size)`, columns = `BM25 | TF-IDF | HYBRID`. Switch metric (`NDCG@K`, `MRR`, `Recall@K`, `Precision@K`, `Hit Rate@K`) and click any cell to inspect that config.
- **Grouped Bar Chart**: top 6 configs ranked by `NDCG@K`.
- **Per-Question Inspector**: filter by `All` / `Hits` / `Misses`, click root-cause chips, search across questions or chunk text, expand any card to inspect exact line numbers, heading breadcrumbs, decomposed `BM25 / TF-IDF / RRF` score bars, and inline green/amber ground-truth span highlights.
- **Dark / Light Mode Toggle** + **Copy MD Summary** button for instant PR comments.

---

## Development & Tests

```bash
pytest -v
```

---

## Roadmap

- Cross-encoder reranker adapter (local & API-based)
- Regression diff mode (`ragxray diff baseline.json candidate.json`) for CI PR gates
- Optional FAISS/Chroma index snapshot import
- Query-rewriting / HyDE A/B evaluator

## License

MIT © 2026 [advikannad78-hash](https://github.com/advikannad78-hash)

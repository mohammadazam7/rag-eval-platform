# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `evaluation.harness.paired_table`: several runs against one baseline, labelled better or
  worse only when the paired interval excludes zero.
- `evaluation.harness.paired_difference`: the per-question difference between two runs on
  the same questions, with a paired bootstrap interval.
- The web page now answers questions in the browser. BM25 retrieval and the extractive
  answerer are ported to TypeScript and tested for parity with the Python pipeline on
  all 44 benchmark questions; answers link to their source passage, and the benchmark
  is shown as charts with 95% ranges. The 3D map is now one of three views.
- `--k` option for the FastAPI benchmark runner, so the answer budget can be changed
  without editing the script; the results header records which budget produced it.
  Thanks to @ompanda01 (#4).

### Fixed
- The `service` extra now caps `opentelemetry-api` below 1.46. Its 1.46.0 release
  breaks the request logger in FastAPI 0.165, so every request failed on a fresh install.
  CI was not affected because it installs from the pinned lock file.

## [1.0.0] - 2026-11-17

### Fixed
- nDCG could exceed 1 when one gold span overlapped several chunks.

### Added
- Milestone 6: the Retrieval Galaxy, a web page (`web/`) that lays the benchmark corpus
  out in 3D by embedding similarity and shows which chunks each retriever found for a
  question against its gold evidence, with a keyboard-navigable table that carries the
  same information without WebGL; `scripts/export_gallery_data.py`, which produces its
  data; a word vector embedder backed by spaCy with its own rows in the benchmark;
  architecture notes; and a pinned development lock file.
- Milestone 5: an HTTP service (`pip install rag-eval[service]`). Index a folder under
  `RAG_EVAL_DATA_ROOT`, ask questions with a choice of retriever and re-ranking and get
  cited answers back, run the evaluation harness over posted gold questions, and inspect
  answers and retrieved passages on a one-page viewer at `/`.
- Milestone 4: evaluation. Gold question sets whose evidence is a verbatim quote
  resolved to a character span; recall, precision and nDCG at k, MRR, citation precision,
  fabricated citations, supported-sentence share, hallucination and abstention; a harness
  that runs configurations on the same questions and reports means with bootstrap
  intervals; and a FastAPI tutorial benchmark (44 questions) with published results.
- Milestone 3: re-ranking and generation. A `Reranker` protocol with a deterministic
  `TermProximityReranker` baseline and `RerankingRetriever`; `build_prompt`, which labels
  passages `[P1]`, `[P2]`, ... within a token budget; `parse_answer`, which resolves
  citations to chunks and records labels the model was never shown; a `Generator`
  protocol with an `ExtractiveStubGenerator` that quotes supporting sentences or
  abstains; and `Answerer`, which runs the full pipeline. `examples/answer.py` shows it
  on a Markdown corpus.
- Milestone 2: retrieval. `BM25Retriever` (Lucene IDF), `DenseRetriever` behind an
  `Embedder` protocol with a dependency-free `HashingEmbedder` baseline,
  `reciprocal_rank_fusion` and a `HybridRetriever` built on it, and on-disk dense
  indexes whose manifest is checked against the chunks and embedder on load.
- Milestone 1: corpus and chunking. `Document` and `Chunk` models with stable,
  span-derived chunk IDs; `FixedWindowChunker` and `SentenceChunker`; a loader for
  Markdown and plain-text corpora with front-matter metadata.
- Project foundation: package layout, CI (ruff, mypy in strict mode, pytest on Python
  3.11 to 3.13), roadmap, issue and pull request templates.

# rag-eval-platform

[![CI](https://github.com/mohammadazam7/rag-eval-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/mohammadazam7/rag-eval-platform/actions/workflows/ci.yml)

Retrieval-augmented question answering over a document collection, with answers that cite
their sources, and an evaluation harness that measures whether a change to chunking,
retrieval or generation made the system better or worse.

> **Status:** v1.0. Chunking, retrieval, re-ranking, cited answers, the evaluation
> harness and the HTTP service are in place, with measured results on a public corpus
> below. [Try it in your browser](https://mohammadazam7.github.io/rag-eval-platform/): ask
> the FastAPI manual a question and see the passage behind the answer.

## Overview

Most RAG prototypes are tuned by reading a handful of answers and deciding they look
right. This project treats the pipeline as a system under test. Every stage is a
swappable component with a fixed interface, and every configuration is scored on the
same question set with the same metrics, so two configurations can be compared on
numbers rather than impressions.

## Architecture

```mermaid
flowchart LR
    D[Documents] --> C[Chunker]
    C --> I1[BM25 index]
    C --> I2[Vector index]
    Q[Question] --> R[Hybrid retriever]
    I1 --> R
    I2 --> R
    R --> RR[Re-ranker]
    RR --> G[Generator]
    G --> A[Answer with citations]
    A --> E[Evaluation harness]
    QS[Question set with gold passages] --> E
    E --> M[Metrics report]
```

| Component | Responsibility |
|---|---|
| Chunker | Split documents into passages with stable IDs and character offsets back into the source |
| Retriever | BM25 and dense retrieval, fused with reciprocal rank fusion |
| Re-ranker | Rescore the top candidates with a more expensive model |
| Generator | Produce an answer constrained to the retrieved passages, citing passage IDs; a deterministic local stub backs the tests |
| Evaluation harness | Retrieval recall@k and MRR against gold passages; answer faithfulness and hallucination rate; side-by-side comparison of configurations |

## Results: FastAPI tutorial benchmark

44 questions over the 51 Markdown files of the FastAPI tutorial (MIT licence, pinned to
one upstream commit): 36 with a verbatim gold quote and 8 the tutorial cannot answer.
Every row uses the same 80 token sentence chunks, the top 4 chunks and the extractive
backend, so the rows differ only in retrieval. Mean with 95% bootstrap interval.

| Configuration | recall@5 | MRR | nDCG@10 | Correct abstention | ms per question |
|---|---|---|---|---|---|
| BM25 | 0.81 [0.67, 0.92] | 0.63 [0.51, 0.75] | 0.71 [0.60, 0.80] | 0.75 [0.61, 0.89] | 6.3 |
| Dense (hashing, 512) | 0.53 [0.36, 0.69] | 0.42 [0.28, 0.57] | 0.48 [0.35, 0.62] | 0.70 [0.57, 0.84] | 0.8 |
| Hybrid (RRF) | 0.75 [0.61, 0.89] | 0.52 [0.40, 0.65] | 0.60 [0.48, 0.72] | 0.70 [0.57, 0.84] | 7.4 |
| Hybrid + re-rank | 0.67 [0.50, 0.81] | 0.56 [0.43, 0.69] | 0.63 [0.51, 0.75] | 0.61 [0.48, 0.75] | 8.0 |
| Dense (word vectors) | 0.42 [0.25, 0.58] | 0.28 [0.17, 0.42] | 0.33 [0.20, 0.46] | 0.55 [0.39, 0.68] | 0.6 |
| Hybrid (BM25 + word vectors) | 0.61 [0.44, 0.78] | 0.49 [0.36, 0.63] | 0.56 [0.43, 0.69] | 0.68 [0.55, 0.82] | 7.6 |

Measured on x86_64 with 2 vCPUs, Python 3.13, one process. Full table with citation and
grounding metrics: [benchmarks/fastapi-tutorial/RESULTS.md](benchmarks/fastapi-tutorial/RESULTS.md).

What the numbers say:

- On short reference prose where questions reuse the documentation's own terms, BM25
  is the strongest single retriever. The hashing embedder is a lexical baseline, not a
  learned model, and fusing it with BM25 costs ranking quality instead of adding it.
- Learned vectors are not automatically better. Averaging spaCy's 300 dimension word
  vectors (`en_core_web_md`, trained on web text) did worse than hashing here, probably
  because an average of word vectors blurs the exact API names these questions turn
  on. A contextual sentence encoder is the comparison that matters, and I have not run
  one on this benchmark yet.
- The intervals are wide at 44 questions. Hybrid and BM25 overlap on every metric, so
  the honest conclusion is "no evidence hybrid helps here", not "hybrid is worse".
  Pairing the runs question by question (`evaluation.harness.paired_difference`) gives
  the same answer with a tighter interval: hybrid minus BM25 is -0.11 MRR
  [-0.23, +0.01] and -0.06 recall@5 [-0.19, +0.06], both still including zero. The
  hashing retriever is the one row the pairing settles: -0.21 MRR [-0.36, -0.06] and
  -0.28 recall@5 [-0.47, -0.08] against BM25, worse beyond the noise.
  `paired_table(bm25_run, other_runs, ["mrr", "recall@5"])` prints that comparison as a
  Markdown table and labels a cell better or worse only when its interval excludes
  zero; everything else reads "within noise".
- Re-ranking moves gold chunks up (MRR and nDCG rise over plain hybrid) but the
  extractive backend then answers fewer answerable questions (20 of 36, against 24 for
  plain hybrid and 25 for BM25), because it keeps only 4 chunks and the re-ranker trades
  recall@5 for order. BM25 abstained on all 8 unanswerable questions; both hybrid rows
  answered one of them.

Reproduce:

```bash
./benchmarks/fastapi-tutorial/fetch_corpus.sh
# optional, for the word vector rows:
pip install -e ".[vectors]" https://github.com/explosion/spacy-models/releases/download/en_core_web_md-3.8.0/en_core_web_md-3.8.0-py3-none-any.whl
python benchmarks/fastapi-tutorial/run.py
# answer from the top 8 chunks instead of 4; retrieval metrics do not change, answer metrics do
python benchmarks/fastapi-tutorial/run.py --k 8 --out /tmp/results-k8.md
```

## Run it as a service

```bash
pip install -e ".[service]"
RAG_EVAL_DATA_ROOT=data/raw uvicorn "rag_eval.service:create_app" --factory
curl -X POST localhost:8000/corpora/fastapi-tutorial
curl -X POST localhost:8000/corpora/fastapi-tutorial/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "When do background tasks run?", "retriever": "bm25"}'
```

Open `http://localhost:8000/` to see the answer next to the passages it was built from,
with the cited ones marked. `POST /corpora/{name}/evaluate` runs the same harness as
`benchmarks/fastapi-tutorial/run.py` on questions you send in the request.

## Try it in your browser

![Asking the manual a question: the quoted answer on the left, its source passage on the right](docs/images/ask-the-manual.png)

[mohammadazam7.github.io/rag-eval-platform](https://mohammadazam7.github.io/rag-eval-platform/)
answers questions about the FastAPI manual with no server behind it. Each sentence of an
answer is a quote, and clicking it opens the passage it came from with that sentence
highlighted. A question the manual cannot answer gets "The manual does not answer this".

- **Ask.** BM25 retrieval and the extractive answerer run in the page. They are a
  TypeScript port of the Python pipeline (`web/src/engine.ts`), and a test requires the
  port to retrieve the same passages, with the same scores, and produce the same answer
  text as the Python code on all 44 benchmark questions. Searching the 979 passages
  takes a few milliseconds.
- **Measured results.** The benchmark table above as charts with their 95% ranges.
- **Map.** The passages laid out in 3D by embedding similarity (PCA on the hashing
  embedder's vectors), with what BM25 and the hybrid retriever found for one question
  against its gold evidence. Without WebGL, or when reduced motion is requested, it
  shows the same information as a keyboard-navigable table.

The page only does what the benchmark's best configuration does: keyword search and
quoted answers. It is not a chat model, and it does not write new sentences.

```bash
python scripts/export_ask_data.py          # writes web/public/ask.json and the parity fixture
python scripts/export_gallery_data.py      # writes web/public/data.json for the map
cd web && npm install && npm run dev
```

## Design decisions

- **Stable passage identity.** A passage ID is derived from the document ID and the
  character span, so a citation remains valid across re-indexing as long as the source
  text does not change.
- **Offsets, not copies.** Each chunk records its character span in the source document.
  Citations can then be traced back to exact text, and faithfulness checks compare an
  answer against the original passage rather than a normalized copy.
- **Deterministic tests.** The generator interface has a local stub that produces
  reproducible output, so the unit and integration tests never call a hosted model.

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
make install
make check
```

## Example: three retrievers, one query

`examples/ask.py` indexes a folder of Markdown and prints the top three chunks from BM25,
the dense retriever and their reciprocal rank fusion, each with its document and the
character span it came from. Run on the architecture docs and decision records of
[nyc-taxi-data-lake](https://github.com/mohammadazam7/nyc-taxi-data-lake):

```bash
python examples/ask.py path/to/docs "why quarantine rejected rows instead of dropping them"
```

![BM25, dense and hybrid results for one query](docs/images/hybrid-retrieval.png)

BM25 ranks the decision record's rationale first on exact terms; the dense retriever
prefers its title and summary. Fusion puts both chunks of the record at the top, ahead
of the architecture note, which neither retriever ranked first. The dense model here is
the dependency-free hashing baseline, so the gap between the two is about lexical
overlap rather than meaning; a sentence-transformer embedder plugs into the same
interface in a later milestone.

## Example: cited answers

`examples/answer.py` runs the whole pipeline: hybrid retrieval, the term-proximity
re-ranker over 30 candidates, a prompt with the top 4 passages labelled `[P1]` to `[P4]`,
and the deterministic extractive backend. Each citation resolves to a document and
character span. Same corpus as above:

```text
$ python examples/answer.py path/to/docs "why quarantine rejected rows instead of dropping them" \
    "how are late arriving records handled" "which cloud region hosts the warehouse"

Q: why quarantine rejected rows instead of dropping them
A: Rejected rows go to the quarantine zone with the first reason code they break; the codes
   are part of the contract because quality checks group by them [P4]. Quarantine rejected
   rows with a reason code [P3].
   [P4] architecture.md [3827:4352]
   [P3] adr/0003-quarantine-instead-of-drop.md [0:350]

Q: how are late arriving records handled
A: There is no incremental or late-arriving-data path beyond re-running a month [P3].
   [P3] architecture.md [7085:7282]

Q: which cloud region hosts the warehouse
A: I don't know.
```

The third question has no answer in the corpus, and the backend abstains rather than
quoting the closest passage. The extractive backend only quotes, so its citations are
correct by construction; it is the reference a model backend is measured against in
milestone 4, where citation precision and abstention on unanswerable questions are
scored over a question set.

## License

MIT

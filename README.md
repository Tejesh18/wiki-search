# wiki-search

[![Live demo](https://img.shields.io/badge/live_demo-runs_in_your_browser-ff7a45?style=flat-square)](https://tejesh18.github.io/wiki-search/)
![Rust](https://img.shields.io/badge/Rust-000000?style=flat-square&logo=rust&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Benchmark](https://img.shields.io/badge/benchmark-BEIR_NQ_·_2.68M_passages-6d8cff?style=flat-square)
![HNSW](https://img.shields.io/badge/HNSW_recall@10-0.954_vs_FAISS_0.949-2ea44f?style=flat-square)
![GitHub Actions](https://img.shields.io/badge/embeddings-27_parallel_runners-2088FF?style=flat-square&logo=githubactions&logoColor=white)

**Try it: [tejesh18.github.io/wiki-search](https://tejesh18.github.io/wiki-search/)**. The Rust engine compiled to WebAssembly, with keyword, vector and hybrid search side by side over a 15,000-passage slice, in your browser.

A search engine over Wikipedia, built from scratch: a BM25 inverted index and an HNSW vector index in Rust, plus hybrid fusion and cross-encoder reranking in Python. Scored on the [Natural Questions](https://github.com/beir-cellar/beir) benchmark (BEIR NQ: 2.68M Wikipedia passages, 3,452 test questions).

## Results

**Search quality** on all 3,452 NQ test questions:

| Retriever | nDCG@10 | recall@50 |
|---|---|---|
| BM25 (this repo, Rust) | 0.305 | 0.685 |
| Dense: bge-small embeddings + this repo's HNSW | **0.497** | 0.871 |
| Hybrid: reciprocal rank fusion of both | 0.462 | **0.876** |

- BM25 matches Anserini's flat BM25 on NQ, so the index, tokenizer and scoring are doing what the reference implementation does.
- Dense retrieval is much better at ranking: +63% nDCG@10 over BM25. NQ questions are written by people ("who sang country roads take me home") and rarely share exact words with the passage that answers them.
- **Fusion didn't help ranking.** Plain RRF gives both lists equal say, and BM25 is far weaker here, so it pulls good dense results down (0.497 → 0.462). It does find slightly more of the right passages in the top 50, which is what a reranker needs. Weighting the fusion, or reranking its output, is the next experiment.

**HNSW vs the standard libraries:** same 2.68M vectors, same settings (M=16, ef_construction=200), one query at a time on one thread, median of 3 rotated rounds:

| ef | mine recall@10 | hnswlib | FAISS | mine p50 | hnswlib p50 | FAISS p50 |
|---|---|---|---|---|---|---|
| 16 | 0.839 | 0.827 | 0.836 | 0.14 ms | 0.15 ms | 0.12 ms |
| 32 | 0.916 | 0.905 | 0.911 | 0.20 ms | 0.21 ms | 0.19 ms |
| 64 | **0.954** | 0.947 | 0.949 | 0.34 ms | 0.35 ms | 0.33 ms |
| 128 | 0.975 | 0.972 | 0.972 | 0.58 ms | 0.60 ms | 0.56 ms |
| 256 | 0.988 | 0.984 | 0.986 | 1.07 ms | 1.09 ms | 1.03 ms |

Recall is measured against exact nearest neighbours. Full output: [`results/ann.txt`](results/ann.txt).

## How it works

```mermaid
flowchart LR
  C["Corpus<br/>2.68M passages"] --> T["Tokenize<br/>lowercase, stopwords, stem"]
  T --> II["Inverted index<br/>varint postings, mmap"]
  II --> BM["BM25 +<br/>block-max MaxScore"]
  C --> E["bge-small embeddings<br/>27 parallel runners"]
  E --> HN["HNSW graph<br/>(written in Rust)"]
  HN --> D["Top-k by cosine"]
  BM --> F["RRF fusion"]
  D --> F
  F --> R["Cross-encoder<br/>rerank"]
```

**Inverted index** ([`src/index.rs`](src/index.rs))
- Postings are delta-encoded doc IDs and term frequencies as varints. The file is memory-mapped, so the OS pages postings in as queries touch them.
- Doc lengths are kept separately for BM25's length normalization.

**BM25 with block-max MaxScore** ([`src/bm25.rs`](src/bm25.rs), [`src/maxscore.rs`](src/maxscore.rs))
- Scoring every document that contains any query word touches most of Wikipedia for common words.
- MaxScore keeps an upper bound per term and per block of 128 postings. It skips documents that can't reach the current top-k without decoding them: same results as exhaustive scoring (checked with `wiki-search compare`), about 3x faster.

**HNSW** ([`src/hnsw.rs`](src/hnsw.rs))
- Layered proximity graph, with the neighbour-selection heuristic from the paper so links spread in different directions instead of clustering.
- Built on all cores: each insert locks only the neighbour list it changes.
- After building, the graph is "frozen": layer 0 becomes one flat array with a fixed slot per node, so search needs no locks or allocation. The distance loop uses eight accumulators so the compiler can vectorize it.

**Embeddings at scale** ([`.github/workflows/embed.yml`](.github/workflows/embed.yml))
- 2.68M passages with bge-small take about 30 hours on one 4-core machine.
- Split into 27 shards on separate GitHub Actions runners, it's done in about 2 hours, at no cost.

**Fusion and reranking** ([`eval/fuse.py`](eval/fuse.py), [`eval/rerank.py`](eval/rerank.py))
- RRF uses only ranks, so BM25 scores and cosine similarities don't need putting on the same scale, and there's nothing to tune on the test set.
- The cross-encoder (ms-marco MiniLM-L6) reads the question and passage together, so it can tell "who founded X" from "who did X found".

## Running it

Needs Rust (stable) and [uv](https://docs.astral.sh/uv/).

```bash
cargo build --release

# BM25
./target/release/wiki-search build data/corpus.jsonl data/index
./target/release/wiki-search query data/index who sang country roads
./target/release/wiki-search run data/index data/queries.jsonl runs/bm25.tsv 50

# HNSW (vectors from embed/, 384-dim float32)
./target/release/wiki-search hnsw-build data/emb/corpus.f32 data/graph 16 200

# score a run against NQ's relevance labels
uv run python eval/score.py data/nq/qrels/test.tsv runs/bm25.tsv
```

The corpus, queries and labels are BEIR NQ from Hugging Face (`BeIR/nq`, `BeIR/nq-qrels`).

## Limits and next steps

- **Reranking hasn't finished yet.** The workflow and script are in place; the scores will go in the table above.
- Fusion is unweighted RRF. A weighted version (tuned on a held-out split, not the test set) should beat dense alone.
- The speed numbers are from a shared cloud CPU, so they're for comparing the three libraries side by side, not absolute.
- The BM25 index is built in memory in one pass, so it needs a few GB of RAM.

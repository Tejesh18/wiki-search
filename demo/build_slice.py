"""Build the data for the in-browser demo: a 15,000-passage slice of BEIR NQ.

The slice contains the relevant passages for 400 real NQ test questions (so the
demo can show whether each engine found the right answer), padded with random
passages. Passages are embedded with the same model and text format as the
full benchmark (bge-small, "title text"), then normalized and quantized to int8
so 15k x 384 vectors fit in ~5.8 MB.

    uv run --with pyarrow --with fastembed --with numpy python demo/build_slice.py \\
        <corpus.parquet> <queries.parquet> <qrels test.tsv> demo/site/data
"""

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from fastembed import TextEmbedding

N_PASSAGES, N_QUESTIONS, SEED = 15_000, 400, 7
MODEL = "BAAI/bge-small-en-v1.5"


def main():
    corpus_path, queries_path, qrels_path, out = sys.argv[1:5]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    qrels = defaultdict(set)
    with open(qrels_path) as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        for qid, doc, rel in r:
            if int(rel) > 0:
                qrels[qid].add(doc)
    qids = sorted(qrels)
    rng.shuffle(qids)
    qids = qids[:N_QUESTIONS]
    needed = set().union(*(qrels[q] for q in qids))

    q = pq.read_table(queries_path, columns=["_id", "text"]).to_pydict()
    qtext = dict(zip(q["_id"], q["text"]))

    corpus = pq.read_table(corpus_path, columns=["_id", "title", "text"])
    ids = corpus.column("_id").to_pylist()
    pos = {d: i for i, d in enumerate(ids)}
    chosen = [pos[d] for d in needed if d in pos]
    pool = [i for i in rng.sample(range(len(ids)), N_PASSAGES * 2) if ids[i] not in needed]
    chosen += pool[: N_PASSAGES - len(chosen)]
    rng.shuffle(chosen)
    sub = corpus.take(chosen).to_pydict()
    passages = [{"id": i, "t": t, "x": x} for i, t, x in zip(sub["_id"], sub["title"], sub["text"])]
    print(f"{len(passages)} passages, {len(needed)} of them answer the {len(qids)} sample questions")

    model = TextEmbedding(MODEL)
    vecs = np.stack(list(model.embed([f"{p['t']} {p['x']}".strip() for p in passages], batch_size=128)))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    np.clip(np.round(vecs * 127), -127, 127).astype(np.int8).tofile(out / "vectors.i8")

    (out / "passages.json").write_text(json.dumps(passages, separators=(",", ":")))
    questions = [{"q": qtext[q], "gold": sorted(qrels[q])} for q in qids if q in qtext]
    (out / "questions.json").write_text(json.dumps(questions, separators=(",", ":")))
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()

"""Latency of the BM25 scoring and top-k selection on a synthetic 200k corpus.

python eval/latency_bench.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from retrieval import _FastBM25, _top_k_indices

N, VOCAB, DOC_LEN, QUERIES = 200_000, 50_000, 150, 100


def pct(fn, inputs):
    ms = []
    for x in inputs:
        t = time.perf_counter()
        fn(x)
        ms.append((time.perf_counter() - t) * 1000)
    return np.percentile(ms, 50), np.percentile(ms, 95)


rng = np.random.default_rng(0)
p = 1 / np.arange(1, VOCAB + 1)
p /= p.sum()  # Zipf-like term frequencies
words = np.array([f"w{i}" for i in range(VOCAB)])
docs = words[rng.choice(VOCAB, size=(N, DOC_LEN), p=p)].tolist()
bm25 = _FastBM25(docs)
del docs
queries = [list(words[rng.choice(VOCAB, size=8, p=p)]) for _ in range(QUERIES)]
scores = [bm25.get_scores(q).astype(np.float32) for q in queries]

for name, fn, inputs in [
    ("BM25 scoring", bm25.get_scores, queries),
    ("top-25, full argsort", lambda s: np.argsort(s)[::-1][:25], scores),
    ("top-25, argpartition", lambda s: _top_k_indices(s, 25), scores),
    ("end to end, full argsort", lambda q: np.argsort(bm25.get_scores(q).astype(np.float32))[::-1][:25], queries),
    ("end to end, argpartition", lambda q: _top_k_indices(bm25.get_scores(q).astype(np.float32), 25), queries),
]:
    p50, p95 = pct(fn, inputs)
    print(f"{name:<26} p50 {p50:7.2f} ms   p95 {p95:7.2f} ms")

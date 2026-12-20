"""Offline evaluation on synthetic data. Inputs are never sent to any service."""
import hashlib
import json
import math
import os
import platform
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import perf_counter as clock

import numpy as np
import onnxruntime as ort
import snowballstemmer
from tokenizers import Tokenizer

DATA = Path("corpus.txt")
OUT = Path(os.environ.get("LAB_OUT", "results"))
OUT.mkdir(exist_ok=True, parents=True)
stem = snowballstemmer.stemmer("russian")


def corpus():
    queries, docs, labels = {}, {}, {}
    groups = DATA.read_text(encoding="utf-8").split("\n", 1)[1].strip().split("\n\n")
    for number, group in enumerate(groups, 1):
        query, *examples = group.strip().splitlines()
        assert len(examples) == 5
        key = f"V{number:02}"
        queries[key] = query
        ids = [f"C{number:02}{i}" for i in range(1, 6)]
        docs.update(zip(ids, examples))
        labels[key] = ids[:3]
    assert len(queries) == 12
    return queries, docs, labels


class Encoder:
    def __init__(self):
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
        self.model = ort.InferenceSession(".models/model.onnx", cfg, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(".models/tokenizer.json")
        self.tok.enable_truncation(max_length=512)

    def __call__(self, text):
        ids = np.asarray([self.tok.encode(text).ids], dtype=np.int64)
        # One unpadded example per call. Mean pooling over all valid tokens.
        feeds = dict(input_ids=ids, attention_mask=np.ones_like(ids), token_type_ids=np.zeros_like(ids))
        vec = self.model.run(None, feeds)[0][0].mean(axis=0)
        vec /= np.linalg.norm(vec)
        assert vec.shape == (384,) and np.isfinite(vec).all()
        return vec


def terms(text):
    return stem.stemWords(re.findall(r"[a-zа-яё0-9]+", text.lower()))


def bm25(query, docs):
    counters = {k: Counter(terms(t)) for k, t in docs.items()}
    avg = sum(map(len, map(terms, docs.values()))) / len(docs)
    scores = Counter()
    for word in sorted(set(terms(query))):
        df = sum(word in counter for counter in counters.values())
        idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        for key, counts in counters.items():
            f = counts[word]
            if f:
                scores[key] += idf * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * sum(counts.values()) / avg))
    return order(scores)


def order(scores):
    return sorted(scores, key=lambda k: (-scores[k], k))


def rank(query, docs, encoder, vectors):
    lex = bm25(query, docs)
    v = encoder("query: " + query)
    dense = order({k: float(v @ vectors[k]) for k in docs})
    fused = Counter()
    for ranking in [lex, dense]:
        for pos, k in enumerate(ranking[:50], 1):
            fused[k] += 1 / (60 + pos)
    return dict(BM25=lex, E5=dense, RRF=order(fused))


def quality(model):
    queries, docs, labels = corpus()
    vectors = {k: model("passage: " + t) for k, t in docs.items()}
    rows = {}
    for key, query in queries.items():
        rows[key] = {}
        for alg, ids in rank(query, docs, model, vectors).items():
            gold = set(labels[key])
            rows[key][alg] = dict(top5=ids[:5], hits3=len(gold.intersection(ids[:3])),
                                  hits5=len(gold.intersection(ids[:5])))
    summary = {}
    for alg in ("BM25", "E5", "RRF"):
        summary[alg] = {m: sum(r[alg][m] for r in rows.values()) for m in ("hits3", "hits5")}
    return dict(dataset=hashlib.sha256(DATA.read_bytes()).hexdigest(), summary=summary, by_query=rows)


def batch(model, workers, texts):
    # Backpressure before admission. Queue wait includes dispatch, excludes producer blocking.
    window = BoundedSemaphore(3 * workers)
    mutex = Lock()
    pending = peak = 0

    def execute(text, arrived):
        nonlocal pending
        start = clock()
        with mutex:
            pending -= 1
        try:
            model("passage: " + text)
            error = 0
        except Exception:
            error = 1
        end = clock()
        window.release()
        return [round(1000 * (v - arrived), 4) for v in (start, end)] + [error]

    futures = []
    start = clock()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for text in texts:
            window.acquire()
            with mutex:
                pending += 1
                peak = max(peak, pending)
            futures.append(pool.submit(execute, text, clock()))
        raw = [f.result() for f in futures]
    elapsed = clock() - start
    a = np.array(raw)
    stats = dict(workers=workers, n=len(raw), seconds=round(elapsed, 4), peak_pending=peak,
                 errors=int(a[:, 2].sum()), docs_s=round((len(raw) - a[:, 2].sum()) / elapsed, 2))
    for col, field in enumerate(["queue_ms", "total_ms"]):
        stats[field] = [round(float(x), 3) for x in np.percentile(a[:, col], [50, 95, 99])]
    return stats, raw


if __name__ == "__main__":
    encoder = Encoder()
    report = quality(encoder)
    print(report["summary"], flush=True)
    # Six copies of each short profile, only to form a longer indexing workload.
    docs = list(corpus()[1].values())
    texts = [" ".join([text] * 6) for text in docs] * 10
    lengths = [len(encoder.tok.encode("passage: " + s).ids) for s in texts]
    for s in texts[:12]:
        encoder("passage: " + s)
    report.update(platform=[platform.system(), platform.machine(), os.cpu_count(),
                            platform.python_version(), ort.__version__],
                  tokens=[min(lengths), float(np.median(lengths)), max(lengths)], batch=[])
    samples = {}
    for w in (1, 4, 8):
        result, samples[w] = batch(encoder, w, texts)
        print(result, flush=True)
        report["batch"].append(result)
    (OUT / "search.json").write_text(json.dumps(report, indent=2))
    (OUT / "timings.json").write_text(json.dumps(samples, separators=(",", ":")))

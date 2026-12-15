#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
# xaiurag — synchronous embedded vector store
# https://github.com/sebyone/xaiurag
#
# Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
#
# This file is dedicated to the public domain (CC0 1.0). The author disclaims
# copyright; the software is provided without any warranty. See the LICENSE
# file at the repository root for the full dedication.

"""Quick functional smoke-test of the in-process FlagEmbedding path.

A developer check that the embedder + reranker load and run (on GPU if
available, else CPU) and that retrieval + rerank rank sensibly. Requires the
optional extra:  pip install "xaiurag[flag]"

    python smoke_test.py
"""
import time

import xaiurag
from xaiurag.local_flag import FlagEmbedder, FlagReranker


def main() -> int:
    try:
        import torch
        cuda = torch.cuda.is_available()
        dev = torch.cuda.get_device_name(0) if cuda else "cpu"
    except Exception:
        cuda, dev = False, "cpu"
    print(f"device: {dev} | cuda={cuda} | fp16={cuda}")

    t0 = time.time()
    emb = FlagEmbedder("BAAI/bge-m3", use_fp16=cuda)
    opts = xaiurag.ClientOptions(metric=xaiurag.DistanceMetric.COSINE_NORMALIZED)
    client = xaiurag.Client(":memory:", embedder=emb, options=opts)
    vs = client.create_store(name="t")
    docs = [
        ("cats.txt", "Cats are domesticated felines; a cat purrs and hunts mice."),
        ("rockets.txt", "A rocket engine burns propellant to reach orbit."),
        ("coffee.txt", "Espresso forces hot water through finely ground coffee."),
    ]
    client.create_file_batch(vs.id, [{"filename": n, "content": c} for n, c in docs])
    print(f"load+ingest: {time.time()-t0:.1f}s")

    q = "a feline that purrs"
    t1 = time.time()
    hits = client.search(vs.id, q, max_results=3)
    print(f"search: {1000*(time.time()-t1):.1f}ms")
    print("retrieval:", [(round(h.score, 3), h.filename) for h in hits])
    assert hits and hits[0].filename == "cats.txt", "top hit should be cats.txt"

    rr = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=cuda)
    order = rr.rerank(q, [h.content for h in hits], top_n=3)
    print("rerank:", [(hits[i].filename, round(s, 3)) for i, s in order])
    assert hits[order[0][0]].filename == "cats.txt", "rerank top should be cats.txt"

    print("OK: embed + search + rerank all in-process")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

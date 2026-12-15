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

"""Fully in-process RAG with xaiurag + FlagEmbedding — no HTTP, no server.

Embedding and reranking run **inside this Python process** via BAAI's
FlagEmbedding library; there is no network endpoint in the retrieval path. Only
the final chat step (optional) talks to a model, and you can drop it to stay
100% local.

Run:
    pip install "xaiurag[flag]"            # xaiurag + FlagEmbedding (+ torch)
    python rag_in_process.py "How does xaiurag store vectors?"

Models (downloaded from Hugging Face on first run, then cached):
    embeddings : BAAI/bge-m3                 (in-process, 1024-dim)
    reranker   : BAAI/bge-reranker-v2-m3     (in-process)
"""

import sys

import xaiurag
from xaiurag.local_flag import FlagEmbedder, FlagReranker

CORPUS = [
    ("xaiurag.txt",
     "xaiurag is a synchronous embedded vector store exposing an API shaped "
     "after OpenAI's Vector Stores resource: stores, files, batches, search."),
    ("storage.txt",
     "xaiurag persists data in a custom append-only binary file-store, with no "
     "SQL and no SQLite. Each chunk embedding is a raw float32 vector; the file "
     "is scanned once on open to rebuild in-RAM indexes."),
    ("indexing.txt",
     "For search xaiurag builds an in-memory index from the stored embeddings: "
     "exact brute-force by default, or a pgvector-style HNSW graph at scale."),
    ("flag.txt",
     "With xaiurag.local_flag the embedding and reranking models run in-process "
     "via FlagEmbedding — no HTTP server and no IPv4 endpoint are involved."),
]


def _has_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def main() -> int:
    question = " ".join(sys.argv[1:]) or "Where does xaiurag keep its data?"

    # Use fp16 on GPU, fp32 on CPU — detected automatically.
    fp16 = _has_cuda()
    print(f"device: {'cuda (fp16)' if fp16 else 'cpu (fp32)'}\n")

    # 1. In-process embedder.
    embedder = FlagEmbedder("BAAI/bge-m3", dimension=1024, use_fp16=fp16)

    # 2. Store, configured for the cheap normalized-cosine path (bge-m3 is unit).
    opts = xaiurag.ClientOptions(metric=xaiurag.DistanceMetric.COSINE_NORMALIZED)
    client = xaiurag.Client(":memory:", embedder=embedder, options=opts)

    vs = client.create_store(name="kb")
    client.create_file_batch(
        vs.id, [{"filename": n, "content": c} for n, c in CORPUS]
    )

    # 3. Retrieve.
    hits = client.search(vs.id, question, max_results=4)
    docs = [h.content for h in hits]

    # 4. In-process rerank (no server).
    reranker = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=fp16)
    order = reranker.rerank(question, docs, top_n=len(docs))

    print(f"question: {question}\n")
    print("-- in-process retrieval + rerank --")
    for rank, (idx, score) in enumerate(order, 1):
        print(f"[{rank}] {score:+.3f}  {hits[idx].filename}: {docs[idx][:70]}")

    # 5. (Optional) ground an answer with a chat model. Comment out to stay
    #    fully offline. Uses whatever xaiurag.Config resolves (remote or local).
    try:
        chat = xaiurag.Config.load().make_chat_client()
        context = "\n".join(docs[i] for i, _ in order)
        answer = chat.complete([
            xaiurag.ChatMessage("system", "Answer only from the context."),
            xaiurag.ChatMessage("user", f"Context:\n{context}\n\nQ: {question}"),
        ])
        print("\n-- answer --\n" + answer)
    except Exception as e:  # chat is optional; retrieval already worked
        print(f"\n(chat step skipped: {e})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

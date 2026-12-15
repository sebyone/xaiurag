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

"""Retrieval-Augmented chat over xaiurag, using the configured network services:

    embeddings : Infinity BAAI/bge-m3            @ 192.168.2.232:8001
    reranker   : vLLM Qwen3-Reranker-0.6B        @ 192.168.2.232:8002
    chat model : vLLM Qwen3-8B                    @ 192.168.2.232:8000

Config comes from config/xaiurag.json (or $XAIURAG_CONFIG). Endpoints can be
overridden with env vars without touching code (see include/xaiurag/config.hpp).

Usage:
    python demochat.py                  # interactive
    python demochat.py "your question"  # single shot
"""

import os
import sys

# Allow running in-tree against the freshly built module.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import xaiurag

CORPUS = [
    ("wsl.txt",
     "WSL2 runs a real Linux kernel in a lightweight VM on Windows. You access "
     "Windows drives under /mnt, e.g. /mnt/e. It is ideal for building Linux "
     "native C++ and Python projects from a Windows host.",
     "tooling"),
    ("storage.txt",
     "xaiurag persists data in its own custom append-only binary file-store, "
     "written from scratch with no SQL and no SQLite. Each chunk embedding is a "
     "raw float32 vector; on open the file is scanned once to rebuild the "
     "in-RAM indexes.",
     "storage"),
    ("indexing.txt",
     "xaiurag builds its own in-memory vector index from the stored embeddings: "
     "exact brute-force by default, or a pgvector-style HNSW graph for large "
     "collections. Metrics: cosine, L2, inner product.",
     "indexing"),
    ("xaiurag.txt",
     "xaiurag is a synchronous embedded vector store that exposes an API shaped "
     "after the OpenAI Vector Stores resource: stores, files, file batches and "
     "semantic search. Data flows only through this API.",
     "product"),
    ("infinity.txt",
     "Infinity and vLLM are inference servers exposing OpenAI-compatible "
     "endpoints for embeddings, reranking and chat. xaiurag uses them to embed "
     "documents, rerank retrieved chunks, and generate grounded answers.",
     "serving"),
]


def main():
    cfg = xaiurag.Config.load()
    print(f"config: {cfg.source_path or '(built-in defaults)'}")
    print(f"embedder profile: {cfg.default_embedder}")
    print(f"chat endpoint   : {cfg.chat.base_url} (model={cfg.chat.model})\n")

    client = cfg.open_client("demochat_py.db")
    print("backend:", client.backend_version())

    vs = client.create_store(name="demochat-py")
    batch = client.create_file_batch(
        vs.id,
        [{"filename": n, "content": t, "metadata": {"topic": topic}}
         for (n, t, topic) in CORPUS],
    )
    print(f"ingested {batch.completed}/{batch.total} files (failed={batch.failed})")

    chat = cfg.make_chat_client() if cfg.chat.base_url else None
    try:
        reranker = cfg.make_rerank_client()
    except Exception:
        reranker = None

    def answer(question):
        hits = client.search(vs.id, question, max_results=8)
        if not hits:
            print("No matching context found.")
            return
        ranked = hits
        if reranker:
            try:
                rr = reranker.rerank(question, [h.content for h in hits], top_n=4)
                ranked = [hits[r.index] for r in rr if 0 <= r.index < len(hits)]
            except Exception as e:
                print(f"[rerank unavailable: {e} — using vector order]")
                ranked = hits[:4]
        else:
            ranked = hits[:4]

        context = "".join(
            f"[{i+1}] ({h.filename}) {h.content}\n" for i, h in enumerate(ranked)
        )
        print("\n-- retrieved context --\n" + context)

        if not chat:
            print("(no chat endpoint configured; context only)")
            return
        messages = [
            xaiurag.ChatMessage("system",
                "You are a helpful assistant. Answer using ONLY the provided "
                "context. Cite sources like [1], [2]. If insufficient, say so."),
            xaiurag.ChatMessage("user",
                f"Context:\n{context}\nQuestion: {question}"),
        ]
        try:
            print("-- answer --\n" + chat.complete(messages))
        except Exception as e:
            print(f"[chat unavailable: {e}]")

    if len(sys.argv) > 1:
        answer(" ".join(sys.argv[1:]))
    else:
        print("\nAsk a question (empty line to quit):")
        while True:
            try:
                line = input("\n> ").strip()
            except EOFError:
                break
            if not line:
                break
            answer(line)

    client.delete_store(vs.id)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: CC0-1.0
# xaiurag — synchronous embedded vector store
# https://github.com/sebyone/xaiurag
#
# Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
#
# This file is dedicated to the public domain (CC0 1.0). The author disclaims
# copyright; the software is provided without any warranty. See the LICENSE
# file at the repository root for the full dedication.

"""xaiurag — synchronous embedded vector store.

A self-contained vector store — a custom append-only binary file-store plus
standalone brute-force / HNSW indexes — behind an API shaped after OpenAI's
Vector Stores resource. Everything is synchronous: each call blocks until the
operation completes. No SQL, no SQLite.

Example
-------
    import xaiurag

    client = xaiurag.Client("store.db")  # or ":memory:"
    vs = client.create_store(name="docs", metadata={"team": "research"})

    client.add_file(vs.id, filename="a.txt", content="Cats purr and hunt mice.")
    client.add_file(vs.id, filename="b.txt", content="Rockets reach orbit.")

    for hit in client.search(vs.id, "a feline that purrs", max_results=3):
        print(f"{hit.score:.3f}  {hit.filename}")

Custom embedder
---------------
    class MyEmbedder(xaiurag.Embedder):
        def dimension(self): return 3
        def model(self): return "my-model"
        def embed(self, texts): return [[0.0, 1.0, 0.0] for _ in texts]

    client = xaiurag.Client(":memory:", embedder=MyEmbedder())

In-process local models (optional, no HTTP server)
--------------------------------------------------
    # pip install "xaiurag[flag]"
    from xaiurag.local_flag import FlagEmbedder, FlagReranker
    client = xaiurag.Client("store.db", embedder=FlagEmbedder("BAAI/bge-m3"))

The ``xaiurag.local_flag`` submodule is imported explicitly (not at package
load) so the core package stays free of the heavy FlagEmbedding/torch deps.
"""

import os as _os

# If an INI ships next to this package and no config was chosen, use it.
_bundled_ini = _os.path.join(_os.path.dirname(__file__), "xaiurag.ini")
if _os.path.exists(_bundled_ini) and not _os.environ.get("XAIURAG_CONFIG"):
    _os.environ["XAIURAG_CONFIG"] = _bundled_ini

from ._xaiurag import (  # noqa: F401,E402
    Client,
    Embedder,
    LocalEmbedder,
    VectorStore,
    VectorStoreFile,
    FileBatch,
    SearchResult,
    FileStatus,
    IndexType,
    DistanceMetric,
    ClientOptions,
    NotFound,
    XaiuragError,
    # network providers + config
    EndpointConfig,
    OpenAIEmbedder,
    ChatClient,
    ChatMessage,
    RerankClient,
    RerankHit,
    Config,
    __version__,
)

__all__ = [
    "Client",
    "Embedder",
    "LocalEmbedder",
    "VectorStore",
    "VectorStoreFile",
    "FileBatch",
    "SearchResult",
    "FileStatus",
    "IndexType",
    "DistanceMetric",
    "ClientOptions",
    "NotFound",
    "XaiuragError",
    "EndpointConfig",
    "OpenAIEmbedder",
    "ChatClient",
    "ChatMessage",
    "RerankClient",
    "RerankHit",
    "Config",
    "__version__",
]

# SPDX-License-Identifier: CC0-1.0
# xaiurag — synchronous embedded vector store
# https://github.com/sebyone/xaiurag
#
# Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
#
# This file is dedicated to the public domain (CC0 1.0). The author disclaims
# copyright; the software is provided without any warranty. See the LICENSE
# file at the repository root for the full dedication.

"""In-process local models for xaiurag via FlagEmbedding — no HTTP, no server.

This module provides a fully **in-process** alternative to the network-backed
providers: the embedding (and optionally reranking) model is loaded directly
into the Python process with BAAI's `FlagEmbedding` library and runs on local
CPU/GPU. There is **no HTTP server, no IPv4 endpoint, no OpenAI-compatible API**
in the path — just function calls.

It is an optional feature. `FlagEmbedding` (and `torch`) are heavy and are *not*
required by the core `xaiurag` package; import this module only when you want the
in-process path:

    pip install "xaiurag[flag]"      # or: pip install FlagEmbedding

Usage
-----
    import xaiurag
    from xaiurag.local_flag import FlagEmbedder, FlagReranker

    emb = FlagEmbedder("BAAI/bge-m3", use_fp16=True)      # in-process embedder
    client = xaiurag.Client("store.db", embedder=emb)

    vs = client.create_store(name="docs")
    client.add_file(vs.id, filename="a.txt", content="Cats purr and hunt mice.")
    hits = client.search(vs.id, "a feline that purrs", max_results=5)

    rr = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)  # in-process rerank
    order = rr.rerank("a feline that purrs", [h.content for h in hits])
    # order -> list of (doc_index, score), best first

Both classes load the model lazily on first use, so constructing them is cheap
and the heavy import happens only when you actually embed / rerank.
"""

from __future__ import annotations

from typing import List, Tuple

import xaiurag


def _require_flag():
    try:
        import FlagEmbedding  # noqa: F401
    except ImportError as e:  # pragma: no cover - env dependent
        raise xaiurag.XaiuragError(
            "FlagEmbedding is not installed. Install the in-process extra with "
            "`pip install \"xaiurag[flag]\"` (or `pip install FlagEmbedding`)."
        ) from e


def _to_float_list(raw) -> List[float]:
    """Coerce a score result to a flat list of Python floats.

    Reranker backends return heterogeneous shapes: a Python float (single pair),
    a list, or a numpy array (any length). ``np.atleast_1d(...).tolist()``
    flattens all of them; we fall back to scalar/iterable handling if numpy is
    absent.
    """
    if hasattr(raw, "tolist"):  # numpy array / torch tensor
        raw = raw.tolist()
    if isinstance(raw, (int, float)):  # single-pair scalar
        return [float(raw)]
    return [float(x) for x in raw]


class FlagEmbedder(xaiurag.Embedder):
    """In-process embedder backed by FlagEmbedding's ``BGEM3FlagModel``.

    Produces dense, L2-normalized embeddings entirely in-process (no server).
    Defaults match the ``bge-m3`` model xaiurag uses elsewhere (1024-dim).

    Parameters
    ----------
    model_name : str
        Hugging Face id of a BGE-M3-style model. Default ``"BAAI/bge-m3"``.
    dimension : int
        Output dimension. Default 1024 (bge-m3 dense).
    use_fp16 : bool
        Load in half precision (faster on GPU; keep False on pure CPU).
    device : str | None
        e.g. ``"cuda"``, ``"cuda:0"``, ``"cpu"``. None lets FlagEmbedding decide.
    batch_size : int
        Encode batch size.
    max_length : int
        Max tokens per input.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        dimension: int = 1024,
        use_fp16: bool = True,
        device: str | None = None,
        batch_size: int = 12,
        max_length: int = 2048,
    ):
        super().__init__()
        self._model_name = model_name
        self._dim = int(dimension)
        self._use_fp16 = use_fp16
        self._device = device
        self._batch_size = int(batch_size)
        self._max_length = int(max_length)
        self._model = None  # lazy

    def _ensure(self):
        if self._model is None:
            _require_flag()
            from FlagEmbedding import BGEM3FlagModel

            kwargs = {"use_fp16": self._use_fp16}
            if self._device is not None:
                kwargs["device"] = self._device
            self._model = BGEM3FlagModel(self._model_name, **kwargs)
        return self._model

    # --- xaiurag.Embedder interface ---

    def dimension(self) -> int:
        return self._dim

    def model(self) -> str:
        return self._model_name

    def embed(self, texts: List[str]) -> List[List[float]]:
        model = self._ensure()
        out = model.encode(
            list(texts),
            batch_size=self._batch_size,
            max_length=self._max_length,
        )
        # BGEM3FlagModel returns {"dense_vecs": ndarray, ...}
        dense = out["dense_vecs"] if isinstance(out, dict) else out
        vecs = [[float(x) for x in row] for row in dense]
        for v in vecs:
            if len(v) != self._dim:
                raise xaiurag.XaiuragError(
                    f"FlagEmbedder dimension mismatch: model returned {len(v)}, "
                    f"expected {self._dim}"
                )
        return vecs


class FlagReranker:
    """In-process reranker backed by FlagEmbedding's ``FlagReranker``.

    Scores (query, document) pairs in-process (no server). Defaults to
    ``BAAI/bge-reranker-v2-m3``, the FlagEmbedding-native companion to bge-m3.

    (The remote stack's ``mxbai-rerank-xsmall-v1`` is a CrossEncoder, not a
    FlagEmbedding model; to use it in-process install ``sentence-transformers``
    and pass ``backend="crossencoder"``.)
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        use_fp16: bool = True,
        device: str | None = None,
        backend: str = "flag",
        batch_size: int = 16,
        max_length: int = 512,
    ):
        self._model_name = model_name
        self._use_fp16 = use_fp16
        self._device = device
        self._backend = backend  # "flag" | "crossencoder"
        self._batch_size = int(batch_size)
        self._max_length = int(max_length)
        self._model = None  # lazy

    def _ensure(self):
        if self._model is not None:
            return self._model
        if self._backend == "crossencoder":
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as e:  # pragma: no cover
                raise xaiurag.XaiuragError(
                    "backend='crossencoder' needs sentence-transformers: "
                    "`pip install sentence-transformers`."
                ) from e
            self._model = CrossEncoder(self._model_name, max_length=self._max_length)
        else:
            _require_flag()
            from FlagEmbedding import FlagReranker as _FR

            kwargs = {"use_fp16": self._use_fp16}
            if self._device is not None:
                kwargs["devices"] = self._device
            self._model = _FR(self._model_name, **kwargs)
        return self._model

    def model(self) -> str:
        return self._model_name

    def scores(self, query: str, documents: List[str]) -> List[float]:
        """Relevance score per document (higher is better), in input order."""
        if not documents:
            return []
        model = self._ensure()
        pairs = [[query, d] for d in documents]
        if self._backend == "crossencoder":
            raw = model.predict(pairs, batch_size=self._batch_size)
        else:
            raw = model.compute_score(pairs, batch_size=self._batch_size)
        return _to_float_list(raw)

    def rerank(
        self, query: str, documents: List[str], top_n: int = 0
    ) -> List[Tuple[int, float]]:
        """Return ``(doc_index, score)`` tuples sorted best-first.

        ``top_n <= 0`` returns all. Note: the HTTP ``RerankClient.rerank``
        returns ``RerankHit`` objects (``.index`` / ``.score``); this returns
        plain tuples, so read them positionally, not by attribute.
        """
        sc = self.scores(query, documents)
        order = sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)
        if top_n and top_n > 0:
            order = order[:top_n]
        return [(i, sc[i]) for i in order]


__all__ = ["FlagEmbedder", "FlagReranker"]

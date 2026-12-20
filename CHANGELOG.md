# Changelog

All notable changes to **xaiurag** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
The current version is also kept in [`VERSION`](VERSION), `CMakeLists.txt`,
`pyproject.toml` and `python/bindings.cpp`.

## [Unreleased]

## [0.9.0] — 2026-12-20

### Added
- **In-engine reranking on `Client`.** `Client::set_reranker(std::shared_ptr<RerankClient>)`
  attaches an optional reranker; `search()` then fetches a wider candidate set,
  re-orders it by `(query, content)` relevance and returns the top `max_results`
  in that order (the hit `score` becomes the rerank score). `has_reranker()`
  reports whether one is attached. Mirrored in the Python binding
  (`Client.set_reranker`, `Client.has_reranker`), with `keep_alive` so the
  reranker outlives the client. **Off by default and fully optional**: with no
  reranker set, `search()` returns pure vector order, exactly as before — no
  behaviour change for existing callers. Reranking now lives *inside* the engine,
  so callers never re-rank above the store; build the reranker with
  `Config::make_rerank_client()` or `RerankClient(EndpointConfig, path)`.
- `doc/xaiurag-setup.md` — setup guide for wiring the embedding and reranking
  connectors: injection vs autogen (from `xaiurag.ini` / env), in C++ and Python.

### Added (earlier, unreleased)
- `extra/server/` — per-hardware install/serve/systemd scripts for a single
  Infinity server hosting both the embedding and reranking models, with profiles
  for **NVIDIA V100** (fp16), **RTX** Ampere/Ada (bf16), **A100/H100** (bf16,
  large batch) and **CPU-only** (fp32).
- A ready-to-copy `xaiurag.ini-example` in each hardware folder, pre-wired to the
  local Infinity server that folder installs.
- Root `VERSION` and `CHANGELOG.md` files.

### Changed
- Server install scripts now carry the model names
  (`installa-bge-m3-mxbai-rerank.sh`, `installa-bge-m3-mxbai-rerank-servizi.sh`,
  `bge-m3-mxbai-rerank-serve.sh`).
- The WSL build driver `build_wsl.sh` was moved to the repository root.

### Removed
- `extra/server/infinity_emb/` — its quick `run.sh` variant duplicated serve
  logic now present in each hardware folder.

## [0.8.23] — 2026-12-15

### Added
- Optional in-process models via FlagEmbedding (`python/xaiurag/local_flag.py`):
  `FlagEmbedder` and `FlagReranker`, no HTTP server required.
- `chat-local` / `[chat.local]` profile for a self-hosted OpenAI-compatible chat
  model, plus local embedding/rerank profiles.
- `XAIURAG_USE_LOCAL` switch to move embeddings + rerank + chat to the local
  profiles without a recompile or file edit.
- Documentation: "How to use it" and "How to compile and install" guides, an
  in-process inference section, and `extra/` / `doc/` references.
- `CLAUDE.md` repository guidance.

### Changed
- **Persistence rewritten**: SQLite replaced by a custom append-only binary
  file-store (`src/binary_store.cpp`) — no SQL, no database dependency.
- HNSW build/search accelerated with AVX2+FMA SIMD distance kernels; default
  `hnsw_ef_construction` raised to 200.
- Added an assume-normalized `cosine_normalized` metric (`1 - dot`) as the cheap
  default; the store L2-normalizes on ingest/query.

### Fixed
- `XAIURAG_USE_LOCAL=0` no longer wrongly enabled local mode (truthy-value
  parsing).
- `FlagReranker.scores` coerces numpy arrays correctly across backends.

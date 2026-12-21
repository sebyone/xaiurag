# Changelog

All notable changes to **xaiurag** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
The current version is also kept in [`VERSION`](VERSION), `CMakeLists.txt`,
`pyproject.toml` and `python/bindings.cpp`.

## [Unreleased]

### Added
- **Total reset.** `Client::reset()` (C++ and Python) empties the whole knowledge
  file — all stores, files, chunks and batches — drops every in-memory index, and
  truncates the file to its 16-byte header; the `Client` stays usable afterwards.
  Backed by a new `BinaryStore::reset()`.
- **`xaiurag_store` static library.** The append-only binary-store primitives are
  split into their own static library (`src/binary_store.cpp` +
  `include/xaiurag/binary_store.hpp` + new `include/xaiurag/store_error.hpp`) that
  links **no libcurl** and no other xaiurag header. The core `xaiurag` library now
  links `xaiurag_store` (PUBLIC). `StoreError` is the store's own exception base;
  the core `Error` derives from it, so existing `catch`/Python `XaiuragError`
  behaviour is unchanged.
- **`xaiurag_store_tool` CLI** (`examples/store_tool.cpp`, built with the
  examples): `stats` / `vacuum` / `reset` / `backup` on a `.db` file, linking only
  `xaiurag_store` — maintenance without the core or libcurl.

### Changed
- **HTTP connection reuse.** The libcurl providers now keep a thread-local CURL
  easy handle warm across calls (reset per request, connections/DNS/TLS caches
  kept) instead of init/cleanup per request, so consecutive same-host
  embed/rerank/chat calls reuse the keep-alive TCP+TLS connection.
- **In-process model cache (Python).** `xaiurag.local_flag` now caches each loaded
  model process-wide (keyed by model name + load params), so constructing another
  `FlagEmbedder`/`FlagReranker` for the same model reuses the loaded weights
  instead of reloading; added `clear_model_cache()` to release them.
- Docs: `reset()` added to the management API in both references; new
  "notes on optimal use" (reset vs vacuum vs delete_store, batching, reusing one
  Client); internals document the library split and connection reuse.

## [0.10.0] — 2026-12-21

### Added
- **Knowledge-file management on `Client`.** Tools to maintain the append-only
  knowledge file, all on the binary store (no SQL):
  - `Client::stats()` → `StoreStats` (file size, live store/file/chunk/batch
    counts, and `reclaimable_bytes` — what a vacuum would drop) to decide *when*
    to clean or back up.
  - `Client::vacuum()` — compact the file in place, dropping tombstoned and
    overwritten records (exposes the binary store's `compact()`); no-op for a
    `":memory:"` client.
  - `Client::backup(dest_path)` — write a compacted, self-contained native
    snapshot that reopens as a `Client` (works for in-memory clients too).
  - `Client::export_jsonl(store_id)` / `Client::import_jsonl(jsonl, into_store_id="")`
    — portable JSON Lines round-trip of a store (metadata, files, chunks and
    embeddings). Import **regenerates IDs**: with no target it creates a new
    store; otherwise it merges into an existing one. Dimension must match.
  All mirrored in the Python binding (`stats`, `vacuum`, `backup`,
  `export_jsonl`, `import_jsonl`) with a new `StoreStats` type. The JSONL codec
  is self-contained (no JSON dependency vendored).
- `doc/xaiurag-refs-{cpp,python}.md` — new "Knowledge-file management" API
  sections plus a "Semantic memory & its management workflow" overview
  (when to clean / back up / export).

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

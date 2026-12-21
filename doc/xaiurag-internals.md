# xaiurag — Internals & Architecture

> Deep-dive into what **xaiurag** is, how it is built, and why.
> For the API reference see [`xaiurag-refs-cpp.md`](xaiurag-refs-cpp.md) (C++) and
> [`xaiurag-refs-python.md`](xaiurag-refs-python.md) (Python).

---

## 1. What xaiurag is

**xaiurag** is a **synchronous, embedded vector store**. It is a single,
self-contained component — a C++ core with a thin Python binding — that stores
documents as vector embeddings and answers **semantic (nearest-neighbour)
search** queries over them.

Its public surface is shaped after **OpenAI's Vector Stores resource**
([reference](https://developers.openai.com/api/reference/go/resources/vector_stores)):
vector stores, files, file batches, and search. Anyone who knows that API knows
xaiurag.

Two design decisions set it apart from a typical "vector DB":

1. **No server, no SQL, no external database.** Persistence is a **custom
   append-only binary file-store** written from scratch — not SQLite, not
   Postgres, not any embedded SQL engine. The only way data goes in or out is
   the xaiurag API.
2. **Everything is synchronous and in-process.** Every call blocks until the
   work is finished locally. There are no callbacks, futures, threads, or
   background workers in the public surface. One `Client` owns one storage file.

Embedding and reranking (the parts that genuinely need a GPU model) are
delegated to **external OpenAI-compatible HTTP services**, configured in
[`../src/xaiurag.ini`](../src/xaiurag.ini). The store itself is pure local CPU.

### Lineage

xaiurag fuses two proven ideas, each reimplemented from scratch so there is
**no runtime dependency** on the originals:

| Idea borrowed | From | How it appears in xaiurag |
|---|---|---|
| A single-file, zero-ops, embedded persistence model | SQLite | `BinaryStore` — a custom append-only binary file, no SQL engine linked |
| Exact and HNSW vector indexing | pgvector | `BruteForceIndex` + `HnswIndex` — standalone C++, no PostgreSQL |

---

## 2. Component map

```
          ┌──────────────────────────────────────────────────────────┐
          │                      Client (public API)                  │
          │   create_store / add_file / search / … (synchronous)      │
          └───────────────┬───────────────────────┬──────────────────┘
                          │                        │
              ┌───────────▼──────────┐   ┌─────────▼───────────────┐
              │     BinaryStore      │   │      VectorIndex        │
              │  append-only file    │   │  BruteForce | HNSW      │
              │  (persistence)       │   │  (in-RAM, per store)    │
              └───────────┬──────────┘   └─────────────────────────┘
                          │                        ▲
                          │ rebuilt on open        │ built from stored vectors
                          └────────────────────────┘

   Embedder (text → vector)                 External services (OpenAI-compatible)
   ├─ LocalEmbedder  (offline, hash)        ├─ /embeddings   (Infinity bge-m3)
   └─ OpenAIEmbedder (HTTP /embeddings) ◀───┤ /rerank        (vLLM reranker)
                                            └─ /chat/completions (vLLM, demochat)
```

### Source layout

| File | Role |
|---|---|
| [`include/xaiurag/xaiurag.hpp`](../include/xaiurag/xaiurag.hpp) | Public C++ API: `Client`, DTOs, option structs, enums |
| [`include/xaiurag/binary_store.hpp`](../include/xaiurag/binary_store.hpp) | Persistence interface (`BinaryStore`) — the `xaiurag_store` lib |
| [`include/xaiurag/store_error.hpp`](../include/xaiurag/store_error.hpp) | `StoreError`, the store lib's own exception base |
| [`include/xaiurag/vector_index.hpp`](../include/xaiurag/vector_index.hpp) | Index interface + `BruteForceIndex`, `HnswIndex` |
| [`include/xaiurag/providers.hpp`](../include/xaiurag/providers.hpp) | `OpenAIEmbedder`, `ChatClient`, `RerankClient` |
| [`include/xaiurag/config.hpp`](../include/xaiurag/config.hpp) | INI/env config loader + factories |
| [`src/xaiurag.cpp`](../src/xaiurag.cpp) | Core API implemented over `BinaryStore` + indexes |
| [`src/binary_store.cpp`](../src/binary_store.cpp) | The append-only binary file-store |
| [`src/vector_index.cpp`](../src/vector_index.cpp) | Distance kernels (AVX2), brute force, HNSW |
| [`src/providers.cpp`](../src/providers.cpp) | libcurl HTTP providers |
| [`src/config.cpp`](../src/config.cpp) | INI parser + env overrides |
| [`examples/store_tool.cpp`](../examples/store_tool.cpp) | `xaiurag_store_tool` CLI — links `xaiurag_store` only (no curl) |
| [`python/bindings.cpp`](../python/bindings.cpp) | pybind11 wrapper (`import xaiurag`) |

### Library split

The C++ build produces **two** static libraries:

- **`xaiurag_store`** — just the binary-store primitives (`binary_store.cpp` +
  `binary_store.hpp` + `store_error.hpp`). It links **no libcurl** and depends on
  no other xaiurag header, so a standalone tool can read or maintain a knowledge
  file without pulling in embeddings, HTTP or the index. `StoreError` is its own
  exception base; the core `Error` (xaiurag.hpp) derives from it, so catching
  `Error` still catches store failures and the Python binding maps the whole
  hierarchy to `XaiuragError`.
- **`xaiurag`** — the core API (`xaiurag.cpp`, `vector_index.cpp`,
  `providers.cpp`, `config.cpp`). It links `xaiurag_store` (PUBLIC) and
  `CURL::libcurl`.

Both the `_xaiurag` Python module and the examples link `xaiurag` and get the
store symbols transitively. The `xaiurag_store_tool` CLI links **only**
`xaiurag_store` — if that ever fails to link against curl/core symbols, the
split has leaked.

---

## 3. Persistence: the append-only binary store

`BinaryStore` is xaiurag's own storage engine. It mirrors SQLite's *model*
(one portable file, open-and-go, crash-tolerant) without any SQL.

### 3.1 File format

```
┌────────────────────────── header (16 bytes) ──────────────────────────┐
│ magic "XAIURAG1" (8) │ uint32 format_version │ uint32 reserved         │
└────────────────────────────────────────────────────────────────────────┘
┌──────────────────────────── record stream ───────────────────────────┐
│ record = uint8 tag │ uint32 length │ payload[length]                   │
│ record = uint8 tag │ uint32 length │ payload[length]                   │
│ …                                                                      │
└────────────────────────────────────────────────────────────────────────┘
```

All integers are little-endian. Record tags:

| Tag | Record | Payload |
|---|---|---|
| 1 | `StoreRec` | id, name, embedding model, dimension, created_at, metadata |
| 2 | `FileRec` | id, store id, batch id, filename, status, counts, metadata |
| 3 | `ChunkRec` | int64 id, store id, file id, chunk index, text, **float32 vector** |
| 4 | `BatchRec` | id, store id, status, totals |
| 5 | `DeleteStore` | store id (tombstone; cascades on replay) |
| 6 | `DeleteFile` | file id (tombstone) |
| 7 | `DeleteChunk` | chunk id (tombstone) |

### 3.2 Writes

Every mutation is a **single append** of one record. Creating a store, adding a
chunk, or deleting a file is one `write()` to the end of the file. There is no
in-place update: a modification is a new record that supersedes the old one on
replay; a delete is a tombstone. This makes writes fast and the format trivially
**crash-safe** — a process killed mid-append leaves at most a torn record at the
very end.

### 3.3 Open / replay

On open, the whole file is read once and replayed start-to-end into in-RAM hash
indexes (`unordered_map` per record type). Replay semantics:

- a later record for the same id supersedes an earlier one;
- a tombstone removes the id (and, for a store, cascades to its files/chunks);
- **torn-tail detection**: if a record's declared `length` runs past the end of
  the file (a crash mid-write), replay stops at that point and the good prefix
  is kept. The next append silently overwrites the torn bytes.

Because the index is rebuilt from the file, **state survives process restarts**
with no separate index file to keep in sync.

### 3.4 Compaction, snapshots & stats

Tombstones and superseded records accumulate under heavy churn, lengthening the
file and the open-time scan. `compact()` rewrites the file containing only the
live records — no tombstones, one record per live object — and atomically swaps
it in. Call it after large deletions.

`compact()`, `save_to(path)` and `compacted_bytes()` share one serializer
(`write_snapshot`): it emits the header then every live store/file/batch/chunk
record and returns the byte count. So `save_to(path)` writes a compacted copy to
any path without touching the live file (used by `Client::backup`), and
`compacted_bytes()` is `write_snapshot`'s length computed *without* writing —
`file_bytes() - compacted_bytes()` is exactly what a `compact()` would reclaim,
surfaced as `StoreStats::reclaimable_bytes`.

`reset()` is the opposite of building up: it clears the in-memory maps, resets
the chunk-id sequence, and (file-backed) truncates the file to its 16-byte
header, reopening the append stream so the store stays usable. It is the total
erase behind `Client::reset()`.

These primitives back the `Client` management API — `stats()`, `vacuum()`
(= `compact()`), `reset()`, `backup()` (= `save_to()`), and the JSONL
`export_jsonl` / `import_jsonl` round-trip (which walk live records and re-insert
with fresh ids). `Client::reset()` also drops every cached in-memory vector
index. The JSONL codec lives in `src/xaiurag.cpp` and depends on no JSON library.

### 3.5 In-memory mode

`:memory:` opens a store with no backing file: the same record/replay machinery
runs against an in-RAM buffer. Ideal for tests and ephemeral pipelines.

---

## 4. Vector indexing

The raw vectors are always persisted by `BinaryStore`. Search is answered by an
**in-RAM `VectorIndex`**, rebuilt from the stored vectors the first time a store
is searched after open. Two implementations share one interface.

### 4.1 BruteForceIndex (default)

An exact full scan: compute the distance from the query to every stored vector,
keep the top-k. **Exact by construction, zero tuning.** Cost is linear in the
number of vectors `N`. Ideal up to ~50 k–100 k vectors, where a scan is still a
couple of milliseconds.

### 4.2 HnswIndex (approximate, pgvector-style)

A **Hierarchical Navigable Small World** graph, reimplemented from the algorithm
pgvector uses:

- multi-layer graph; a node's top layer is `floor(-ln(U) · mL)`, `mL = 1/ln(M)`;
- `M` bidirectional neighbours per node per layer, **`M0 = 2·M` at layer 0**;
- greedy descent from the entry point through the upper layers, then a
  beam search of width `ef` at layer 0;
- neighbour selection uses pgvector's heuristic prune (keep a candidate only if
  it is closer to the query than to any already-kept neighbour).

Two parameters control the recall/cost trade-off:

- **`ef_construction`** (build-time): width of the candidate beam while wiring
  each new node. Higher → a better graph and a higher *reachable* recall
  ceiling, at a one-time build cost. Default **200**.
- **`ef_search`** (query-time): beam width at search. Higher → higher recall,
  lower QPS. Default **40**.

Query cost is near-constant in `N`, so HNSW's advantage over brute force grows
with the dataset (≈13× at 20 k, ≈64× at 100 k in our benchmarks).

### 4.3 Search epoch optimisation

`search_layer` marks visited nodes with a per-search **epoch stamp** in a flat
array instead of allocating a hash set each query. Resetting the "visited" set
is a single integer increment, which measurably cuts per-query overhead on large
graphs.

---

## 5. Distance metrics & SIMD

Four metrics are available (`DistanceMetric` / `[index] metric`):

| Metric | Meaning | Notes |
|---|---|---|
| `cosine` | full cosine similarity | safe for any vector magnitude |
| `l2` | Euclidean distance | score mapped as `1/(1+d)` |
| `ip` | inner (dot) product | score is the dot product |
| `cosine_normalized` | cosine assuming unit-length vectors → `1 − dot` | ~3× cheaper; store L2-normalizes on ingest/query so it stays correct even for custom embedders |

### SIMD kernels

The dot-product and squared-L2 kernels have an **AVX2 + FMA** implementation
selected at **runtime via CPUID** (`__builtin_cpu_supports`), with a scalar
fallback on non-AVX2 CPUs and for the odd tail of a vector whose length is not a
multiple of 8. Both index build and search are distance-bound, so both speed up.

- Measured HNSW build at N=20 000/dim 256: **~39 s (scalar) → ~7 s (AVX2)**, a
  5.7× reduction at identical recall.
- `cosine_normalized` on top (one dot instead of three): build **7.1 s → 3.9 s**.
- Combined, the HNSW build runs **~10× faster** than the original scalar full
  cosine path.

`simd_enabled()` reports whether the AVX2 kernel is active.

---

## 6. The ingestion & search pipeline

### add_file (synchronous)

```
content ──▶ chunk_text(chunk_size, overlap) ──▶ Embedder.embed(batch)
         ──▶ ChunkRec per chunk (text + float32 vector) appended to BinaryStore
         ──▶ FileRec (status=completed) appended
         ──▶ in-RAM index invalidated (rebuilt lazily on next search)
```

Chunking is character-based with overlap (`chunk_size` ≈ 800, `chunk_overlap`
≈ 100 by default). If the embedder (e.g. a remote endpoint) throws, the file is
recorded `failed` with `last_error` and nothing partial is indexed.

### search (synchronous)

```
query ──▶ Embedder.embed([query]) ──▶ VectorIndex.search(k)
      ──▶ hydrate hits from BinaryStore (text + file metadata)
      ──▶ apply metadata_filter + score_threshold ──▶ ranked SearchResult[]
```

`score` is a *similarity* (higher = closer): cosine similarity for the cosine
metrics, `1/(1+d)` for L2, the dot product for IP.

---

## 7. Embeddings, reranking & chat (external services)

The text→vector step is pluggable through the `Embedder` interface. Shipped
implementations:

- **`LocalEmbedder`** — deterministic, offline, dependency-free feature-hashing
  embedder (same text → same vector). Default; perfect for tests and
  reproducible runs. No network, no API key.
- **`OpenAIEmbedder`** — calls `POST {base_url}/embeddings` on any
  OpenAI-compatible server (Infinity, vLLM, TEI in OpenAI mode).
- **Custom** — implement `Embedder` in C++ or subclass `xaiurag.Embedder` in
  Python. One store = one embedder; its dimension is fixed at store creation.

Two companion HTTP clients (used by the `demochat` RAG example, not by the store
itself):

- **`RerankClient`** — `POST {base_url}/rerank`, returns `{index, relevance_score}`
  hits; used to re-order retrieved chunks before answering.
- **`ChatClient`** — `POST {base_url}/chat/completions`; grounds an answer on the
  retrieved context. (When a reasoning model returns `content: null`, the client
  falls back to the `reasoning` field.)

All three are libcurl-based, synchronous, and throw `xaiurag::Error` on
transport/HTTP failure.

#### Connection reuse

All HTTP goes through one `http_post_json`, which uses a **thread-local CURL
easy handle** kept alive across calls rather than a fresh
`curl_easy_init`/`cleanup` per request. Each call does `curl_easy_reset` (which
clears options but **keeps** the handle's live connections and DNS/TLS session
caches) and re-sets its options, so consecutive same-host embed/rerank/chat
requests **reuse the keep-alive TCP+TLS connection** — no new handshake per
call. A handle is thread-local because a CURL handle is not thread-safe and a
`Client` is single-threaded; it is cleaned up at thread exit. This is why
**reusing one long-lived `Client`** (rather than reopening per request) matters
for throughput: the first provider call pays the handshake, the rest ride the
warm connection.

The Python in-process path (`python/xaiurag/local_flag.py`) is the analogue for
local models: it caches each loaded model **process-wide** (keyed by model name
+ load params) so repeated `FlagEmbedder`/`FlagReranker` construction never
reloads the weights; `clear_model_cache()` releases them.

### Default topology (verified live)

| Role | Endpoint | Model | Server |
|---|---|---|---|
| Embeddings | `http://192.168.2.232:8001/embeddings` | `BAAI/bge-m3` (1024-dim) | Infinity |
| Reranker | `http://192.168.2.232:8002/rerank` | `Qwen/Qwen3-Reranker-0.6B` | vLLM |
| Chat | `http://192.168.2.232:8000/v1/chat/completions` | `Qwen/Qwen3-8B` | vLLM |

No auth on the local network (`api_key` optional).

### Local (self-hosted) alternative

The same embedding and reranking models can run on your own GPU via a single
[Infinity](https://github.com/michaelfeil/infinity) server (OpenAI-compatible,
one port for both models):

| Role | Local model | Endpoint |
|---|---|---|
| Embeddings | `BAAI/bge-m3` | `http://localhost:7997/embeddings` |
| Reranker | `mixedbread-ai/mxbai-rerank-xsmall-v1` | `http://localhost:7997/rerank` |
| Chat | `Qwen/Qwen2.5-3B-Instruct` (vLLM) | `http://localhost:8000/v1` |

Setting `XAIURAG_USE_LOCAL=1` makes the config loader switch the active embedder
to the `*-local` profile and use the `[rerank.local]` and `[chat.local]`
sections — no recompile.
Deployment scripts tuned for **NVIDIA V100 16 GB** and **RTX 3060 Ti 8 GB** are
in [`../extra/server/`](../extra/server/).

---

## 8. Configuration

Config is an **INI file** ([`../src/xaiurag.ini`](../src/xaiurag.ini)) plus
environment overrides. Resolution order:

1. explicit path passed to `Config::load(path)`
2. `$XAIURAG_CONFIG`
3. `./xaiurag.ini`, `./src/xaiurag.ini`, `../src/xaiurag.ini`
4. built-in offline defaults (LocalEmbedder only)

Sections: `[embeddings]` (+ `[embeddings.<name>]` profiles), `[chat]`,
`[rerank]`, `[index]` (`type`, `metric`, `hnsw_m`, `hnsw_ef_construction`,
`hnsw_ef_search`). Per-field env overrides (no recompile): `XAIURAG_EMBED_BASE_URL`,
`XAIURAG_EMBED_MODEL`, `XAIURAG_EMBED_DIM`, `XAIURAG_CHAT_BASE_URL`,
`XAIURAG_CHAT_MODEL`, `XAIURAG_RERANK_BASE_URL`, `XAIURAG_RERANK_MODEL`,
`XAIURAG_RERANK_PATH`, `XAIURAG_API_KEY`, `XAIURAG_CONFIG`.

The Python package also auto-points `XAIURAG_CONFIG` at the `xaiurag.ini` bundled
inside the wheel, so `import xaiurag` works with sensible defaults out of the box.

---

## 9. Threading, errors & limits

- **Threading**: a `Client` is **not** thread-safe. Use one per thread, or
  serialise access. There are no internal threads.
- **Errors**: methods throw `xaiurag::Error` (a `std::runtime_error`); a missing
  id throws `xaiurag::NotFound` (subclass). In Python these surface as
  `xaiurag.XaiuragError` and `xaiurag.NotFound`.
- **Identity**: ids are opaque strings (`vs_…`, `file_…`, `batch_…`); timestamps
  are Unix seconds (int64).
- **Memory**: once a store is opened, its vectors and index live in RAM. Budget
  `≈ N × dim × 4 bytes` for vectors plus the HNSW graph (`≈ N × M × 2 × 8` bytes
  at layer 0). See the README's *"Configuring large graphs (> 200 k)"* section.
- **Metadata**: a flat `str → str` map, usable as an exact-match
  `metadata_filter` in search.
- **Pagination**: `list_*` take `limit` and an `after` cursor (an id).

---

## 10. Build & packaging

- **C++**: `libxaiurag` is a static library built by CMake from the sources
  above; it links only `CURL::libcurl`. The examples (`demo`, `demochat`,
  `benchmark`) are compiled **from the same tree** alongside the library, so a
  single `cmake --build` gives you runnable binaries for an immediate smoke test.
- **Python**: `pybind11` builds the `_xaiurag` extension, linking the same
  static core. `scikit-build-core` packages a wheel containing the compiled
  module and the bundled `xaiurag.ini` — `pip install .` yields an importable
  `xaiurag` module with no SQL/DB runtime dependency.

See the README for prerequisites and exact build commands.

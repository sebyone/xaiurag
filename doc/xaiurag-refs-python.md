# xaiurag — Python API Reference

Reference for the Python module `xaiurag` (a pybind11 binding over the same C++
core). For the architecture see [`xaiurag-internals.md`](xaiurag-internals.md); for C++
see [`xaiurag-refs-cpp.md`](xaiurag-refs-cpp.md).

Every call is **synchronous** and blocks until done. Failures raise
`xaiurag.XaiuragError`; a missing id raises `xaiurag.NotFound` (a subclass).

```python
import xaiurag
```

> On import, if an `xaiurag.ini` ships next to the package (it does, in the
> wheel) and `$XAIURAG_CONFIG` is unset, it is used automatically — so defaults
> work out of the box.

---

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Exceptions](#exceptions)
- [`Client`](#client)
  - [Reranking (optional)](#reranking-optional)
  - [Stores](#stores)
  - [Files](#files)
  - [File batches](#file-batches)
  - [Search](#search)
  - [Knowledge-file management](#knowledge-file-management)
- [Semantic memory & its management workflow](#semantic-memory--its-management-workflow)
- [DTOs](#dtos)
- [Enums & `ClientOptions`](#enums--clientoptions)
- [Embedders](#embedders)
- [Config & network providers](#config--network-providers)
- [Worked examples](#worked-examples)

---

## Install

```bash
# from the repo root, inside your environment
pip install .
# or install a built wheel
pip install dist/xaiurag-0.10.0-*.whl
```

Requires a C++17 toolchain, CMake ≥ 3.16, `pybind11`, and libcurl dev headers at
build time (see the README prerequisites). The installed module has **no SQL or
database runtime dependency**.

```python
import xaiurag
print(xaiurag.__version__)                       # "0.10.0"
c = xaiurag.Client(":memory:")
print(c.backend_version())
# xaiurag-binary-v1 (append-only binary store) / index: brute-force
```

---

## Quick start

```python
import xaiurag

client = xaiurag.Client("store.db")              # persistent file; or ":memory:"
vs = client.create_store(name="docs", metadata={"team": "research"})

client.add_file(vs.id, filename="cats.txt",
                content="Cats are felines; a cat purrs and hunts mice.",
                metadata={"topic": "animals"})

for hit in client.search(vs.id, "a feline that purrs", max_results=5):
    print(f"{hit.score:.3f}  {hit.filename}: {hit.content[:50]}")
```

---

## Exceptions

```python
xaiurag.XaiuragError      # base for all xaiurag failures
xaiurag.NotFound          # subclass; raised for a missing id
```

```python
try:
    client.retrieve_store("vs_missing")
except xaiurag.NotFound as e:
    print("no such store:", e)
except xaiurag.XaiuragError as e:
    print("xaiurag error:", e)
```

---

## `Client`

```python
Client(db_path: str,
       embedder: Embedder | None = None,
       options: ClientOptions = ClientOptions())
```

- `db_path` — file path (created if absent) or `":memory:"`.
- `embedder` — `None` ⇒ built-in `LocalEmbedder(256)`.
- `options` — index/metric selection (see below).

```python
client.backend_version() -> str
```

### Reranking (optional)

```python
client.set_reranker(reranker: RerankClient | None) -> None
client.has_reranker() -> bool
```

- `set_reranker` attaches a `RerankClient` so `search()` re-orders its hits
  in-engine by `(query, content)` relevance; pass `None` to detach. **Off by
  default** — with no reranker, `search()` returns pure vector order. Build one
  with `Config().make_rerank_client()` or `RerankClient(EndpointConfig(...))`.
  The reranker is kept alive for as long as it is attached.
- `has_reranker` reports whether one is attached.

### Stores

```python
create_store(name: str = "", metadata: dict[str,str] = {}) -> VectorStore
retrieve_store(store_id: str) -> VectorStore                  # raises NotFound
modify_store(store_id: str, name: str | None = None,
             metadata: dict[str,str] | None = None) -> VectorStore
list_stores(limit: int = 20, after: str = "") -> list[VectorStore]
delete_store(store_id: str) -> None                            # cascades
```

```python
vs = client.create_store(name="kb", metadata={"env": "prod"})
client.modify_store(vs.id, name="kb-renamed")
for s in client.list_stores():
    print(s.id, s.name, "files=", s.file_count)
```

### Files

```python
add_file(store_id: str, filename: str, content: str,
         metadata: dict[str,str] = {},
         chunk_size: int = 800, chunk_overlap: int = 100) -> VectorStoreFile
retrieve_file(store_id: str, file_id: str) -> VectorStoreFile
list_files(store_id: str, limit: int = 20, after: str = "") -> list[VectorStoreFile]
delete_file(store_id: str, file_id: str) -> None
```

`add_file` is synchronous: on return the file is `COMPLETED`, or `FAILED` with
`last_error` set (check `status`; it does not raise on an embedding failure).

```python
f = client.add_file(vs.id, filename="doc.txt", content=long_text,
                    chunk_size=1000, chunk_overlap=150)
if f.status == xaiurag.FileStatus.FAILED:
    print("ingest failed:", f.last_error)
```

### File batches

```python
create_file_batch(store_id: str, files: list[dict]) -> FileBatch
retrieve_file_batch(store_id: str, batch_id: str) -> FileBatch
list_batch_files(store_id: str, batch_id: str, limit: int = 20) -> list[VectorStoreFile]
```

Each file dict has keys `filename`, `content` (required) and optional
`metadata`, `chunk_size`, `chunk_overlap`.

```python
b = client.create_file_batch(vs.id, [
    {"filename": "a.txt", "content": "...", "metadata": {"k": "v"}},
    {"filename": "b.txt", "content": "..."},
])
print(f"{b.completed}/{b.total} ok, {b.failed} failed")
```

### Search

```python
search(store_id: str, query: str, max_results: int = 10,
       metadata_filter: dict[str,str] = {},
       score_threshold: float | None = None) -> list[SearchResult]
```

```python
hits = client.search(vs.id, "learning and layers",
                     max_results=5,
                     metadata_filter={"topic": "ml"},
                     score_threshold=0.2)
for h in hits:
    print(f"{h.score:.3f}  {h.filename}  {h.content[:60]}")
```

When a reranker is attached (see [Reranking](#reranking-optional)), `search()`
fetches a wider candidate set, has the reranker re-order it, and returns the top
`max_results` in that order — `score` is then the rerank score. `metadata_filter`
and `score_threshold` still apply at the vector stage. With no reranker, results
are in vector-similarity order.

### Knowledge-file management

Maintain the single append-only knowledge file this `Client` owns (no SQL). See
[*Semantic memory & its management workflow*](#semantic-memory--its-management-workflow)
for when to use each.

```python
stats() -> StoreStats                              # sizes, counts, reclaimable
vacuum() -> None                                   # compact in place (clean)
reset() -> None                                    # empty EVERYTHING (truncate to header)
backup(dest_path: str) -> None                     # native snapshot, reopens as Client
export_jsonl(store_id: str) -> str                 # portable JSONL export
import_jsonl(jsonl: str, into_store_id: str = "") -> str  # merge, fresh IDs
```

```python
st = client.stats()
print(st)   # <StoreStats file_bytes=... stores=1 files=2 chunks=7 reclaimable=0>
if st.file_backed and st.reclaimable_bytes * 2 > st.file_bytes:
    client.vacuum()                     # reclaim when >50% of the file is waste

client.backup("snapshot.db")            # restore point before a risky change

dump = client.export_jsonl(vs.id)       # portable text export (embeddings incl.)
new_id = other.import_jsonl(dump)       # -> new store, fresh IDs
other.import_jsonl(dump, into_store_id=existing_id)   # or merge into a store

client.reset()                          # wipe the whole knowledge file
```

- **`vacuum()`** rewrites the file with only live records; a no-op for a
  `":memory:"` client.
- **`reset()`** empties the whole knowledge file (all stores/files/chunks/
  batches), drops every in-memory index, and truncates the file to its header.
  **Irreversible**; the `Client` stays usable afterwards.
- **`backup(dest_path)`** writes a compacted, self-contained copy that reopens as
  a `Client` (works in-memory too); overwrites `dest_path`.
- **`export_jsonl` / `import_jsonl`** round-trip a store as JSON Lines. Import
  **always regenerates IDs**: with no `into_store_id` a new store is created
  (its id returned); otherwise records merge into that store. The destination
  embedding dimension must match the export's.

**Notes on optimal use**

- **Choose the right eraser:** `delete_store` drops one store, `vacuum` reclaims
  dead space while keeping data, `reset` discards everything. Deletes *grow* the
  append-only file until a `vacuum`.
- **Batch ingests** with `create_file_batch` (or larger `add_file` inputs) so
  embedding round-trips are amortized.
- **Reuse one `Client`:** it keeps the in-memory indexes and a warm keep-alive
  HTTP connection to a network embedder/reranker/chat; re-opening per operation
  rebuilds the index from disk and re-does the TLS handshake.
- **Local models are process-cached:** `xaiurag.local_flag` loads each model once
  per process and shares it across `FlagEmbedder`/`FlagReranker` instances — reuse
  them (or at least the process) and call `clear_model_cache()` to free memory.

---

## Semantic memory & its management workflow

A xaiurag **knowledge file** *is* a semantic memory: the file behind a `Client`
holds your stores, files, and every chunk's text **and embedding**. Searching
recalls by meaning; adding a file forms a memory; the file persists across
restarts (the index is rebuilt from stored embeddings on open).

The store is **append-only**, so every change — `modify_store`, a re-added file,
any `delete_*` — *grows* the file (new record or tombstone) rather than editing
in place. That keeps writes crash-safe but lets dead weight accumulate. Manage
it with four tools:

| Tool | Does | Use as |
|---|---|---|
| `stats()` | sizes, live counts, `reclaimable_bytes` | health check — read first |
| `vacuum()` | rewrite in place, drop dead records | **clean / compact** |
| `reset()` | empty everything, truncate to header | **wipe / start over** |
| `backup(dest)` | native snapshot, reopens as a `Client` | **restore point** |
| `export_jsonl` / `import_jsonl` | portable JSONL, fresh IDs | **move / merge / archive** |

**When:**

- **`stats()` first** — cheap; drive decisions from `reclaimable_bytes` vs
  `file_bytes`.
- **`vacuum()`** after bulk deletes / many re-imports, or when reclaimable is
  ≳ 20–50 % of the file. Safe, idempotent; no-op for `":memory:"`.
- **`backup()`** before anything risky (big import, embedder change, upgrade) and
  on a rotation. The snapshot is pre-compacted. Restore = open the backup as a
  `Client`, or copy it over the live path while no `Client` holds it.
- **`export_jsonl` / `import_jsonl`** to move a store across machines or
  xaiurag versions, or to archive it readably. Larger/slower than `backup()`
  (embeddings as text) but format-portable. Import regenerates IDs, so it is
  always safe against a populated store — new store, or merge with
  `into_store_id`.

```python
st = client.stats()
client.backup(f"backups/knowledge-{today}.db")       # restore point first
if st.file_backed and st.reclaimable_bytes * 2 > st.file_bytes:
    client.vacuum()                                   # then reclaim
```

No SQL, no `VACUUM` statement, no external service — all on the binary store.
See the [C++ reference](xaiurag-refs-cpp.md#semantic-memory--management-workflow)
for the long-form overview.

---

## DTOs

Read-only attributes.

```python
VectorStore:     id, name, embedding_model, dimension, created_at, file_count, metadata
VectorStoreFile: id, vector_store_id, filename, status, created_at,
                 chunk_count, last_error, metadata
FileBatch:       id, vector_store_id, status, created_at, total, completed, failed
SearchResult:    file_id, filename, chunk_index, content, score, metadata
StoreStats:      file_backed, path, file_bytes, store_count, file_count,
                 chunk_count, batch_count, reclaimable_bytes   # from Client.stats()
```

```python
FileStatus.IN_PROGRESS | COMPLETED | FAILED | CANCELLED
```

---

## Enums & `ClientOptions`

```python
xaiurag.IndexType.BRUTE_FORCE | HNSW
xaiurag.DistanceMetric.COSINE | L2 | INNER_PRODUCT | COSINE_NORMALIZED

xaiurag.ClientOptions(
    index: IndexType = IndexType.BRUTE_FORCE,
    metric: DistanceMetric = DistanceMetric.COSINE,
    hnsw_M: int = 16,
    hnsw_ef_construction: int = 64,
    hnsw_ef_search: int = 40,
)
```

- `BRUTE_FORCE` — exact scan, no tuning (best ≤ ~100 k vectors).
- `HNSW` — approximate graph, near-constant query time (best at scale).
- `COSINE_NORMALIZED` — `1 − dot`, ~3× cheaper; correct because the store
  L2-normalizes on ingest/query. Use for unit-length embeddings.

```python
opt = xaiurag.ClientOptions(
    index=xaiurag.IndexType.HNSW,
    metric=xaiurag.DistanceMetric.COSINE_NORMALIZED,
    hnsw_ef_construction=200,
    hnsw_ef_search=64,
)
client = xaiurag.Client("big.db", options=opt)
```

---

## Embedders

```python
class Embedder:              # subclass to plug in any provider
    def dimension(self) -> int: ...
    def model(self) -> str: ...
    def embed(self, texts: list[str]) -> list[list[float]]: ...

xaiurag.LocalEmbedder(dim: int = 256)   # deterministic, offline (default)
```

**Custom embedder (any provider):**

```python
class MyEmbedder(xaiurag.Embedder):
    def dimension(self): return 1536
    def model(self): return "text-embedding-3-small"
    def embed(self, texts):
        resp = openai_client.embeddings.create(model=self.model(), input=texts)
        return [d.embedding for d in resp.data]

client = xaiurag.Client("store.db", embedder=MyEmbedder())
```

**In-process embedder & reranker** (`xaiurag.local_flag`, no server/HTTP — needs
`pip install "xaiurag[flag]"`):

```python
from xaiurag.local_flag import FlagEmbedder, FlagReranker

emb = FlagEmbedder("BAAI/bge-m3", use_fp16=True)      # loads in this process
client = xaiurag.Client("store.db", embedder=emb)

rr = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)
for idx, score in rr.rerank("a feline", [h.content for h in hits]):
    print(score, hits[idx].filename)
```

The embedding and reranking models run **inside the process** (local CPU/GPU) —
no HTTP, no IPv4 endpoint. See [`extra/in_process_flag/`](../extra/in_process_flag/).
`use_fp16=True` on GPU; `False` on pure CPU.

**Built-in HTTP embedder** (`OpenAIEmbedder`, no Python code needed):

```python
ec = xaiurag.EndpointConfig(base_url="http://192.168.2.232:8001",
                            model="BAAI/bge-m3")
emb = xaiurag.OpenAIEmbedder(ec, dimension=1024)
client = xaiurag.Client("store.db", embedder=emb)
```

---

## Config & network providers

```python
cfg = xaiurag.Config.load()               # resolves xaiurag.ini + env overrides
cfg.source_path                           # which ini was used ("" = defaults)
cfg.default_embedder                      # e.g. "bge-m3"
cfg.index                                 # ClientOptions from [index]

client = cfg.open_client("store.db")      # Client wired to default embedder + index
emb    = cfg.make_embedder()              # default profile
emb2   = cfg.make_embedder("bge-m3")      # named profile
chat   = cfg.make_chat_client()           # ChatClient
rerank = cfg.make_rerank_client()         # RerankClient
```

**Providers directly:**

```python
# EndpointConfig(base_url="", model="", api_key="", timeout_seconds=30)

rr = xaiurag.RerankClient(
    xaiurag.EndpointConfig(base_url="http://192.168.2.232:8002",
                           model="Qwen/Qwen3-Reranker-0.6B"), path="/rerank")
for h in rr.rerank("a feline", ["cats purr", "rockets fly"], top_n=2):
    print(h.index, round(h.score, 4))     # RerankHit: .index, .score

chat = xaiurag.ChatClient(
    xaiurag.EndpointConfig(base_url="http://192.168.2.232:8000/v1",
                           model="Qwen/Qwen3-8B"))
answer = chat.complete(
    [xaiurag.ChatMessage("system", "Answer only from the context."),
     xaiurag.ChatMessage("user",   "What is xaiurag?")],
    temperature=0.2, max_tokens=512)
```

---

## Worked examples

- [`python/examples/demochat.py`](../python/examples/demochat.py) — full RAG
  pipeline (embed → search → rerank → chat) against the configured services.
- [`python/tests/test_python.py`](../python/tests/test_python.py) — exercises the
  whole API offline.

```bash
cd python
python3 examples/demochat.py "How does xaiurag store vectors?"
python3 tests/test_python.py
```

### Minimal RAG, end to end

```python
import xaiurag

cfg    = xaiurag.Config.load()
client = cfg.open_client("kb.db")
rerank = cfg.make_rerank_client()
chat   = cfg.make_chat_client()

vs = client.create_store(name="kb")
client.create_file_batch(vs.id, [
    {"filename": "a.txt", "content": "xaiurag is an embedded vector store."},
    {"filename": "b.txt", "content": "It uses a custom append-only binary store."},
])

q    = "Where does xaiurag keep its data?"
hits = client.search(vs.id, q, max_results=4)
docs = [h.content for h in hits]

order = rerank.rerank(q, docs, top_n=len(docs))      # reorder by relevance
context = "\n".join(docs[h.index] for h in order)

answer = chat.complete([
    xaiurag.ChatMessage("system", "Answer only from the context."),
    xaiurag.ChatMessage("user",   f"Context:\n{context}\n\nQuestion: {q}"),
])
print(answer)
```

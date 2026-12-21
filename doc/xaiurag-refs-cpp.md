# xaiurag — C++ API Reference

Reference for the synchronous C++ library `libxaiurag`
(header [`xaiurag/xaiurag.hpp`](../include/xaiurag/xaiurag.hpp)).
For the architecture see [`xaiurag-internals.md`](xaiurag-internals.md); for Python see
[`xaiurag-refs-python.md`](xaiurag-refs-python.md).

All names live in namespace `xaiurag`. Every call is **synchronous** and blocks
until done. Failures throw `xaiurag::Error`; a missing id throws
`xaiurag::NotFound`.

```cpp
#include "xaiurag/xaiurag.hpp"
using namespace xaiurag;
```

---

## Contents

- [Quick start](#quick-start)
- [Errors](#errors)
- [Embedders](#embedders)
- [Data types (DTOs)](#data-types-dtos)
- [Option structs](#option-structs)
- [Index selection: `ClientOptions`](#index-selection-clientoptions)
- [`Client`](#client)
  - [Reranking (optional)](#reranking-optional)
  - [Stores](#stores)
  - [Files](#files)
  - [File batches](#file-batches)
  - [Search](#search)
  - [Knowledge-file management](#knowledge-file-management)
- [Semantic memory & management workflow](#semantic-memory--management-workflow)
- [Configuration (`Config`)](#configuration-config)
- [Network providers](#network-providers)
- [Build & link](#build--link)
- [Worked examples](#worked-examples)

---

## Quick start

```cpp
#include "xaiurag/xaiurag.hpp"
#include <cstdio>
using namespace xaiurag;

int main() {
  Client client("store.db");               // persistent file; or ":memory:"

  CreateStoreOptions cs; cs.name = "docs";
  VectorStore vs = client.create_store(cs);

  AddFileOptions f;
  f.filename = "cats.txt";
  f.content  = "Cats are domesticated felines; a cat purrs and hunts mice.";
  f.metadata = {{"topic", "animals"}};
  client.add_file(vs.id, f);               // chunk + embed + index, synchronously

  SearchOptions so; so.query = "a feline that purrs"; so.max_results = 5;
  for (const auto& hit : client.search(vs.id, so))
    std::printf("%.3f  %s\n", hit.score, hit.filename.c_str());
}
```

---

## Errors

```cpp
class Error    : public std::runtime_error;   // base for all xaiurag failures
class NotFound : public Error;                 // a requested id does not exist
```

```cpp
try {
  auto vs = client.retrieve_store("vs_missing");
} catch (const NotFound& e) {
  std::fprintf(stderr, "no such store: %s\n", e.what());
} catch (const Error& e) {
  std::fprintf(stderr, "xaiurag error: %s\n", e.what());
}
```

---

## Embedders

```cpp
class Embedder {
 public:
  virtual int dimension() const = 0;                    // fixed, > 0
  virtual std::vector<std::vector<float>>
      embed(const std::vector<std::string>& texts) = 0; // batch text → vectors
  virtual std::string model() const = 0;                // stored on each store
};
```

| Implementation | Use |
|---|---|
| `LocalEmbedder(int dim = 256)` | deterministic, offline, dependency-free; default |
| `OpenAIEmbedder(EndpointConfig, int dim)` | HTTP `POST {base_url}/embeddings` |
| *your subclass* | plug in any provider |

A store is bound to **one** embedder; its `dimension()` is fixed at store
creation. If `Client` is constructed with a null embedder, it owns an internal
`LocalEmbedder(256)`.

**Custom embedder:**

```cpp
class ConstEmbedder : public Embedder {
 public:
  int dimension() const override { return 4; }
  std::string model() const override { return "demo-const"; }
  std::vector<std::vector<float>> embed(
      const std::vector<std::string>& texts) override {
    return std::vector<std::vector<float>>(texts.size(),
                                           {0.1f, 0.2f, 0.3f, 0.4f});
  }
};

auto emb = std::make_shared<ConstEmbedder>();
Client client("store.db", emb);
```

---

## Data types (DTOs)

```cpp
using Metadata = std::map<std::string, std::string>;
std::string meta_get(const Metadata&, const std::string& key);  // "" if absent

enum class FileStatus { kInProgress, kCompleted, kFailed, kCancelled };
std::string to_string(FileStatus);

struct VectorStore {
  std::string id;              // "vs_..."
  std::string name;
  std::string embedding_model;
  int         dimension = 0;
  int64_t     created_at = 0;  // Unix seconds
  int         file_count = 0;  // files with status == completed
  Metadata    metadata;
};

struct VectorStoreFile {
  std::string id;              // "file_..."
  std::string vector_store_id;
  std::string filename;
  FileStatus  status = FileStatus::kInProgress;
  int64_t     created_at = 0;
  int         chunk_count = 0;
  std::string last_error;      // non-empty only when status == kFailed
  Metadata    metadata;
};

struct FileBatch {
  std::string id;              // "batch_..."
  std::string vector_store_id;
  FileStatus  status = FileStatus::kInProgress;
  int64_t     created_at = 0;
  int total = 0, completed = 0, failed = 0;
};

struct SearchResult {
  std::string file_id;
  std::string filename;
  int         chunk_index = 0;
  std::string content;         // the matched chunk text
  float       score = 0.0f;    // similarity; higher is closer
  Metadata    metadata;        // file metadata
};

struct StoreStats {            // returned by Client::stats()
  bool        file_backed = false;  // false for a ":memory:" client
  std::string path;                 // knowledge-file path ("" when in-memory)
  int64_t     file_bytes = 0;       // current on-disk size
  int         store_count = 0;      // live vector stores
  int         file_count = 0;       // live files
  int64_t     chunk_count = 0;      // live embedded chunks
  int         batch_count = 0;      // live file batches
  int64_t     reclaimable_bytes = 0;// bytes a vacuum() would drop
};
```

---

## Option structs

```cpp
struct CreateStoreOptions {
  std::string name;
  Metadata    metadata;
};

struct AddFileOptions {
  std::string filename;        // display name
  std::string content;         // UTF-8 text to ingest
  Metadata    metadata;
  int chunk_size    = 800;     // characters per chunk (approximate)
  int chunk_overlap = 100;     // overlap between consecutive chunks
};

struct SearchOptions {
  std::string query;
  int         max_results = 10;
  Metadata    metadata_filter;           // hit's file metadata must contain all pairs
  std::optional<float> score_threshold;  // drop hits below this similarity
};

struct ListParams {
  int         limit = 20;      // 1..100
  std::string after;           // pagination cursor (an id)
};
```

---

## Index selection: `ClientOptions`

```cpp
enum class IndexType      { kBruteForce, kHnsw };
enum class DistanceMetric { kCosine, kL2, kInnerProduct, kCosineNormalized };

struct ClientOptions {
  IndexType      index  = IndexType::kBruteForce;
  DistanceMetric metric = DistanceMetric::kCosine;
  int hnsw_M               = 16;   // HNSW only
  int hnsw_ef_construction = 64;   // HNSW build-time beam width
  int hnsw_ef_search       = 40;   // HNSW query-time beam width
};
```

- `kBruteForce` — exact full scan, no tuning (best ≤ ~100 k vectors).
- `kHnsw` — approximate graph, near-constant query time (best at scale).
- `kCosineNormalized` — `1 − dot`, ~3× cheaper; correct because the store
  L2-normalizes on ingest/query. Use it when embeddings are unit-length.

```cpp
ClientOptions opt;
opt.index  = IndexType::kHnsw;
opt.metric = DistanceMetric::kCosineNormalized;
opt.hnsw_ef_construction = 200;
opt.hnsw_ef_search       = 64;
Client client("big.db", nullptr, opt);
```

---

## `Client`

```cpp
explicit Client(const std::string& db_path,
                std::shared_ptr<Embedder> embedder = nullptr,
                const ClientOptions& options = {});
~Client();                              // non-copyable
```

- `db_path` — a file path (created if absent) or `":memory:"`.
- `embedder` — null ⇒ internal `LocalEmbedder(256)`; a supplied embedder must
  outlive the `Client`.

```cpp
std::string backend_version();          // diagnostics, e.g.
// "xaiurag-binary-v1 (append-only binary store) / index: brute-force"
```

### Reranking (optional)

```cpp
void set_reranker(std::shared_ptr<RerankClient> reranker);  // null ⇒ detach
bool has_reranker() const;
```

Attach a `RerankClient` and `search()` re-orders its vector hits in-engine by
`(query, content)` relevance, returning the top `max_results` in that order (the
hit `score` becomes the rerank score). **Off by default**: with no reranker set,
`search()` returns pure vector order — no behaviour change. Build one with
`Config::make_rerank_client()` or `RerankClient(EndpointConfig, path)`. The
reranker is shared and must outlive the `Client` while attached.

### Stores

```cpp
VectorStore create_store(const CreateStoreOptions&);
VectorStore retrieve_store(const std::string& store_id);           // throws NotFound
VectorStore modify_store(const std::string& store_id,
                         const std::optional<std::string>& name,
                         const std::optional<Metadata>& metadata);
std::vector<VectorStore> list_stores(const ListParams& = {});
void delete_store(const std::string& store_id);                    // cascades
```

```cpp
CreateStoreOptions cs; cs.name = "kb"; cs.metadata = {{"env", "prod"}};
VectorStore vs = client.create_store(cs);

client.modify_store(vs.id, std::string("kb-renamed"), std::nullopt);
for (const auto& s : client.list_stores())
  std::printf("%s  %s  files=%d\n", s.id.c_str(), s.name.c_str(), s.file_count);
```

### Files

```cpp
VectorStoreFile add_file(const std::string& store_id, const AddFileOptions&);
VectorStoreFile retrieve_file(const std::string& store_id,
                              const std::string& file_id);
std::vector<VectorStoreFile> list_files(const std::string& store_id,
                                        const ListParams& = {});
void delete_file(const std::string& store_id, const std::string& file_id);
```

`add_file` is synchronous: on return the file is `kCompleted`, or `kFailed` with
`last_error` set (it does not throw for an embedding failure — check `status`).

```cpp
AddFileOptions f;
f.filename = "doc.txt";
f.content  = long_text;
f.chunk_size = 1000; f.chunk_overlap = 150;
VectorStoreFile vf = client.add_file(vs.id, f);
if (vf.status == FileStatus::kFailed)
  std::fprintf(stderr, "ingest failed: %s\n", vf.last_error.c_str());
```

### File batches

```cpp
FileBatch create_file_batch(const std::string& store_id,
                            const std::vector<AddFileOptions>& files);
FileBatch retrieve_file_batch(const std::string& store_id,
                              const std::string& batch_id);
std::vector<VectorStoreFile> list_batch_files(const std::string& store_id,
                                              const std::string& batch_id,
                                              const ListParams& = {});
```

```cpp
std::vector<AddFileOptions> files;
for (auto& [name, text] : corpus) {
  AddFileOptions o; o.filename = name; o.content = text; files.push_back(o);
}
FileBatch b = client.create_file_batch(vs.id, files);
std::printf("batch %s: %d/%d ok, %d failed\n",
            b.id.c_str(), b.completed, b.total, b.failed);
```

### Search

```cpp
std::vector<SearchResult> search(const std::string& store_id,
                                 const SearchOptions&);
```

```cpp
SearchOptions so;
so.query          = "learning and layers";
so.max_results    = 5;
so.metadata_filter = {{"topic", "ml"}};   // only hits whose file has topic=ml
so.score_threshold = 0.2f;                 // drop weak matches

for (const auto& r : client.search(vs.id, so))
  std::printf("[%.3f] %-14s %s\n",
              r.score, r.filename.c_str(), r.content.substr(0, 60).c_str());
```

With a reranker attached (see [Reranking](#reranking-optional)), `search()`
fetches a wider candidate set, has the reranker re-order it, and returns the top
`max_results` in that order — `score` is then the rerank score. `metadata_filter`
and `score_threshold` apply at the vector stage either way.

### Knowledge-file management

Tools for maintaining the single append-only knowledge file a `Client` owns —
all on the binary store, no SQL. See the companion overview
[*Semantic memory & its management workflow*](#semantic-memory--management-workflow)
below for when to use each.

```cpp
StoreStats stats() const;                      // sizes, counts, reclaimable
void        vacuum();                          // compact in place (drop tombstones)
void        reset();                           // empty EVERYTHING (truncate to header)
void        backup(const std::string& dest);   // native snapshot that reopens as a Client
std::string export_jsonl(const std::string& store_id);        // portable export
std::string import_jsonl(const std::string& jsonl,
                         const std::string& into_store_id = "");  // merge, fresh IDs
```

`StoreStats` fields: `file_backed`, `path`, `file_bytes`, `store_count`,
`file_count`, `chunk_count`, `batch_count`, `reclaimable_bytes` (bytes a
`vacuum()` would drop).

```cpp
auto st = client.stats();
if (st.reclaimable_bytes > st.file_bytes / 2) client.vacuum();   // >50% waste

client.backup("snapshot.db");                   // before a risky change

std::string dump = client.export_jsonl(vs.id);  // move knowledge elsewhere
std::string new_id = other.import_jsonl(dump);   // new store, fresh IDs
other.import_jsonl(dump, existing_id);           // or merge into an existing store

client.reset();                                  // wipe the whole knowledge file
```

- **`vacuum()`** rewrites the file with only live records (exposes the binary
  store's `compact()`); a no-op for a `":memory:"` client.
- **`reset()`** empties the entire knowledge file — all stores, files, chunks and
  batches — drops every in-memory index, and truncates the file to its 16-byte
  header. **Irreversible**; the `Client` stays usable for new data afterwards.
- **`backup(dest)`** writes a compacted, self-contained copy in the native
  format; it reopens directly as a `Client`. Works for in-memory clients too.
- **`export_jsonl` / `import_jsonl`** round-trip a store as JSON Lines (store
  header, then file + chunk lines, embeddings included). Import **always
  regenerates IDs** so it never collides: with no `into_store_id` it creates a
  new store (returning its id); otherwise it merges into that store. The
  destination embedding `dimension` must match the export's.

---

## Semantic memory & management workflow

A xaiurag **knowledge file** *is* a semantic memory: the single append-only
binary file behind a `Client` holds your vector stores, their files, and every
chunk's text **and embedding**. Searching it is recalling by meaning; adding a
file is forming a memory; the file on disk is the long-term store that survives
process restarts (an index is rebuilt from the persisted embeddings on open).

Because the store is **append-only**, every change *grows* the file: a
`modify_store`, a re-added file, or a `delete_*` appends a new record or a
tombstone rather than editing in place. That is what makes writes crash-safe (a
torn tail is detected and ignored on the next open), but it means the file
accumulates dead weight over time. The three management tools below keep that
in check.

### What each tool is for

| Tool | What it does | Think of it as |
|---|---|---|
| `stats()` | sizes, live counts, `reclaimable_bytes` | a health check — read before deciding |
| `vacuum()` | rewrite in place, drop tombstones/overwrites | **clean / compact** the memory |
| `backup(dest)` | native compacted snapshot that reopens as a `Client` | a **restore point** |
| `export_jsonl` / `import_jsonl` | portable JSONL round-trip, fresh IDs | **move / merge / archive** knowledge |

### When to use which

- **Check first — `stats()`.** It is cheap (in-memory counts + one file stat).
  Drive every decision from it, especially `reclaimable_bytes` vs `file_bytes`.

- **Clean — `vacuum()`** when the file has accumulated dead records: after bulk
  deletes, after many re-imports or `modify_store` calls, or on a schedule for a
  long-lived store. A good rule of thumb is **reclaimable ≳ 20–50 % of
  `file_bytes`**. It is safe and idempotent; it only ever rewrites live data.
  Skip it for `":memory:"` (no file) — it is a no-op there.

  ```cpp
  auto s = client.stats();
  if (s.file_backed && s.reclaimable_bytes * 2 > s.file_bytes)
    client.vacuum();                       // >50% of the file is reclaimable
  ```

- **Back up — `backup(dest)`** *before* anything risky (a large batch import, a
  schema/embedder change, an upgrade), and on a rotation for durability. The
  snapshot is already compacted, so a backup doubles as a vacuum you can keep.
  Restoring is just opening the backup file as a `Client`, or copying it over the
  live path while no `Client` holds it.

- **Export — `export_jsonl`** to move a store to another machine or another
  xaiurag version, to archive it in a readable form, or to diff/inspect it. It is
  text (one JSON object per line), so it survives format-version changes that a
  raw binary copy would not. It is larger and slower than `backup()` because
  embeddings are written as numbers — prefer `backup()` for same-version
  durability, `export_jsonl` for portability.

- **Import — `import_jsonl`** to load an export. It **regenerates all IDs**, so
  it is always safe to run against a populated store:
  - *new store* (no `into_store_id`): a clean restore/clone — returns the new id.
  - *merge* (`into_store_id` given): folds the export's files into an existing
    store. The embedding `dimension` must match, or it throws.

### A typical maintenance loop

```cpp
auto s = client.stats();
std::printf("file=%lld B, live: %d stores / %d files / %lld chunks, reclaimable=%lld B\n",
            (long long)s.file_bytes, s.store_count, s.file_count,
            (long long)s.chunk_count, (long long)s.reclaimable_bytes);

client.backup("backups/knowledge-" + today() + ".db");   // restore point first
if (s.reclaimable_bytes * 2 > s.file_bytes) client.vacuum();   // then reclaim
```

Everything here is synchronous and uses only the binary store — there is no SQL,
no `VACUUM` statement, and no external service involved.

### Notes on optimal use

- **Pick the right eraser.** `delete_store(id)` drops one store (appends
  tombstones — the file *grows* until a `vacuum()`); `vacuum()` reclaims that
  dead space while keeping all live data; `reset()` discards **everything** and
  truncates the file. Reach for `reset()` only to start a knowledge file over,
  not to trim it.
- **Reclaim in one pass, not continuously.** Every delete/overwrite is an append,
  so churn inflates the file. Don't `vacuum()` after each delete — batch the
  deletions, then `vacuum()` once (or on a schedule), guided by
  `reclaimable_bytes`.
- **Batch your ingests.** Each `add_file` makes an embedding round-trip. For many
  documents use `create_file_batch(store_id, files)` (or group inputs) so the
  embedder sees larger batches and the HTTP cost is amortized across them.
- **Reuse one `Client`.** A `Client` keeps the per-store vector indexes in memory
  (built once from the persisted embeddings on first search) and, for a
  network-backed embedder/reranker/chat, holds a **warm keep-alive HTTP
  connection** (see [internals](xaiurag-internals.md)). Re-opening a `Client` per
  operation throws both away — reopening rebuilds the index from disk and
  re-does the TCP+TLS handshake on the next provider call. Keep one `Client` per
  store (or per thread) alive for the life of the work.
- **`:memory:` for throwaway work.** It runs the same machinery with no file;
  `backup()` / `export_jsonl` still serialize it if you later want to keep it.

The binary-store primitives also ship as a standalone static library
(`xaiurag_store`, no libcurl) with a CLI, `xaiurag_store_tool`
(`stats` / `vacuum` / `reset` / `backup` on a `.db` file) — handy for
maintenance without linking the whole core. See
[Build & link](#build--link) and the [internals](xaiurag-internals.md).

---

## Configuration (`Config`)

Header [`xaiurag/config.hpp`](../include/xaiurag/config.hpp). Loads
[`xaiurag.ini`](../src/xaiurag.ini) + env overrides and builds clients for you.

```cpp
#include "xaiurag/config.hpp"

Config cfg = Config::load();               // resolves ini path (see internals §8)

// Open a Client wired to the default embedder + [index] section:
std::unique_ptr<Client> client = cfg.open_client("store.db");

// Or build pieces individually:
std::shared_ptr<Embedder>     emb   = cfg.make_embedder();        // default profile
std::shared_ptr<Embedder>     bge   = cfg.make_embedder("bge-m3");
std::shared_ptr<ChatClient>   chat  = cfg.make_chat_client();
std::shared_ptr<RerankClient> rerank = cfg.make_rerank_client();
```

```cpp
struct Config {
  std::map<std::string, EmbedderProfile> embedders;
  std::string default_embedder;
  EndpointConfig chat;
  RerankConfig   rerank;
  ClientOptions  index;        // from the [index] section
  std::string    source_path;  // which ini was used ("" = built-in defaults)
  // factories: make_embedder / open_client / make_chat_client / make_rerank_client
};
```

---

## Network providers

Header [`xaiurag/providers.hpp`](../include/xaiurag/providers.hpp). Synchronous
libcurl clients for OpenAI-compatible servers; they throw `Error` on
transport/HTTP failure.

```cpp
struct EndpointConfig {
  std::string base_url;        // "http://192.168.2.232:8001"
  std::string model;
  std::string api_key;         // "" => no Authorization header
  int timeout_seconds = 30;
};
```

**OpenAIEmbedder** — `POST {base_url}/embeddings`:

```cpp
EndpointConfig ec; ec.base_url = "http://192.168.2.232:8001";
ec.model = "BAAI/bge-m3";
auto emb = std::make_shared<OpenAIEmbedder>(ec, /*dimension=*/1024);
Client client("store.db", emb);           // now every ingest/query hits bge-m3
```

**RerankClient** — `POST {base_url}{path}` (`/rerank`):

```cpp
EndpointConfig rc; rc.base_url = "http://192.168.2.232:8002";
rc.model = "Qwen/Qwen3-Reranker-0.6B";
RerankClient rr(rc, "/rerank");
for (const RerankHit& h : rr.rerank("a feline", {"cats purr", "rockets fly"}, 2))
  std::printf("doc %d  score %.4f\n", h.index, h.score);
```

**ChatClient** — `POST {base_url}/chat/completions`:

```cpp
EndpointConfig cc; cc.base_url = "http://192.168.2.232:8000/v1";
cc.model = "Qwen/Qwen3-8B";
ChatClient chat(cc);
ChatParams p; p.temperature = 0.2f; p.max_tokens = 512;
std::string answer = chat.complete({
    {"system", "Answer only from the context."},
    {"user",   "What is xaiurag?"}}, p);
```

---

## Build & link

With CMake, add this repo and link the target:

```cmake
add_subdirectory(xaiurag)                 # provides the `xaiurag` target
target_link_libraries(myapp PRIVATE xaiurag)
# xaiurag links CURL::libcurl transitively; no SQL/DB dependency.
```

The library is a static `libxaiurag.a`; headers are under `include/xaiurag/`.
The repo's own examples (`demo`, `demochat`, `benchmark`) are built from the same
tree, so `cmake --build build` produces ready-to-run binaries.

---

## Worked examples

- [`examples/demo.cpp`](../examples/demo.cpp) — full CRUD + search, offline
  (LocalEmbedder), no network needed.
- [`examples/demochat.cpp`](../examples/demochat.cpp) — RAG pipeline:
  embed → search → rerank → chat against the configured services.
- [`examples/benchmark.cpp`](../examples/benchmark.cpp) — brute-force vs HNSW
  recall/latency at scale.

```bash
./build/demo                                   # offline demo
./build/demochat "How does xaiurag store vectors?"   # live RAG
./build/benchmark 100000 256 1000 10 ncosine 200     # benchmark
```

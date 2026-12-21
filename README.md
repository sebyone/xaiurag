# xaiurag

**xaiurag** is a synchronous, embedded **vector store** that fuses two ideas
into a single self-contained component:

- the **single-file, zero-ops persistence model of SQLite** — reimplemented
  here as a **custom append-only binary file-store** (no SQL engine, no library
  dependency), and
- the **vector-indexing algorithms of pgvector** (exact and HNSW
  nearest-neighbour), reimplemented as **standalone C++** with no PostgreSQL
  dependencies.

Data goes in and out **exclusively through the xaiurag API**, which is shaped
after **OpenAI's Vector Stores API**
([reference](https://developers.openai.com/api/reference/go/resources/vector_stores)):
vector stores, files, file batches, and semantic search. Everything is
**synchronous** — each call blocks until the work is done locally; no futures,
callbacks, or background workers.

Embedding and reranking are delegated to **external OpenAI-compatible services**
configured in [`src/xaiurag.ini`](src/xaiurag.ini).

Two front ends over one C++ core:

- a **C++ library** (`libxaiurag`, header `xaiurag/xaiurag.hpp`), and
- a **Python module** (`import xaiurag`), built via pybind11.

Developed by the **development team of Sebyone S.r.l.** —
<developers@sebyone.it>. Released into the **public domain** (see
[License](#license)).

---

## Documentation

| Document | Contents |
|---|---|
| **This README** | Overview, prerequisites, supported environments, build & usage |
| [`doc/xaiurag-setup.md`](doc/xaiurag-setup.md) | **Setup**: wiring the embedding & reranking connectors — injection vs autogen (config) |
| [`doc/xaiurag-internals.md`](doc/xaiurag-internals.md) | Architecture & internals: binary store, indexes, SIMD, pipelines |
| [`doc/xaiurag-refs-cpp.md`](doc/xaiurag-refs-cpp.md) | **C++ API reference** with examples |
| [`doc/xaiurag-refs-python.md`](doc/xaiurag-refs-python.md) | **Python API reference** with examples |
| [Performance](#performance) · [Large graphs > 200 k](#configuring-large-graphs--200-k-vectors) | Benchmarks and tuning |

### Table of contents

- [How to use it](#how-to-use-it)
- [How to compile and install](#how-to-compile-and-install-xaiurag)
- [Architecture](#architecture-what-comes-from-where)
- [API surface](#api-surface-mirrors-openai-vector-stores)
- [Network services & configuration](#network-services--configuration)
- [In-process inference & local models](#in-process-inference--local-models)
- [Performance](#performance)
- [Configuring large graphs (> 200 k)](#configuring-large-graphs--200-k-vectors)
- [Prerequisites & supported environments](#prerequisites--supported-environments)
- [Build & test](#build--test)
- [C++ usage](#c-usage) · [Python usage](#python-usage)
- [Semantics & notes](#semantics--notes)
- [Repository layout](#repository-layout)
- [Developers & contact](#developers--contact) · [License](#license)

---

## How to use it

The shortest path to a working vector store, in each language. Full details are
in [Build & test](#build--test) and the API references
([C++](doc/xaiurag-refs-cpp.md) · [Python](doc/xaiurag-refs-python.md)).

### 1. Get it

**Python** — build and install the module (needs a C++17 toolchain, CMake,
libcurl, pybind11; see [Prerequisites](#prerequisites--supported-environments)):

```bash
pip install .                 # from the repo root
# optional in-process local models (CPU/GPU, no server):
pip install ".[flag]"
```

**C++** — build the library and the example binaries:

```bash
cmake -S . -B build -DXAIURAG_BUILD_PYTHON=OFF
cmake --build build -j$(nproc)
# add_subdirectory(xaiurag) + target_link_libraries(app PRIVATE xaiurag) to use it
```

### 2. Use it — Python

```python
import xaiurag

# Open a store (a file, or ":memory:"). Default embedder is offline & built-in.
client = xaiurag.Client("store.db")

# Create a store, add documents (chunked + embedded + indexed synchronously).
vs = client.create_store(name="docs", metadata={"team": "research"})
client.add_file(vs.id, filename="cats.txt",
                content="Cats are felines; a cat purrs and hunts mice.",
                metadata={"topic": "animals"})

# Semantic search.
for hit in client.search(vs.id, "a feline that purrs", max_results=5):
    print(f"{hit.score:.3f}  {hit.filename}: {hit.content[:50]}")
```

### 3. Use it — C++

```cpp
#include "xaiurag/xaiurag.hpp"
using namespace xaiurag;

Client client("store.db");                       // or ":memory:"
CreateStoreOptions cs; cs.name = "docs";
VectorStore vs = client.create_store(cs);

AddFileOptions f;
f.filename = "cats.txt";
f.content  = "Cats are felines; a cat purrs and hunts mice.";
client.add_file(vs.id, f);                        // synchronous

SearchOptions so; so.query = "a feline that purrs"; so.max_results = 5;
for (const auto& hit : client.search(vs.id, so))
    printf("%.3f  %s\n", hit.score, hit.filename.c_str());
```

### 4. Use real models (optional)

By default the built-in `LocalEmbedder` runs offline — great for tests. For real
embeddings/reranking/chat, point xaiurag at models **remotely** or **on your own
host (CPU or GPU)**:

| Want | Do this |
|---|---|
| Remote OpenAI-compatible services | edit `[embeddings]/[rerank]/[chat]` in [`src/xaiurag.ini`](src/xaiurag.ini) |
| Self-hosted server (one Infinity, both models) | run [`extra/server/`](extra/server/) then `export XAIURAG_USE_LOCAL=1` |
| In-process, no server (Python) | `pip install ".[flag]"` → `from xaiurag.local_flag import FlagEmbedder` |

See [Network services & configuration](#network-services--configuration) and
[In-process inference & local models](#in-process-inference--local-models).

### 5. Try the examples

```bash
./build/demo                                      # offline C++ demo (no network)
./build/demochat "How does xaiurag store vectors?"   # full RAG against configured models
./build/benchmark 100000 256 1000 10 ncosine 200     # brute-force vs HNSW
python extra/in_process_flag/rag_in_process.py "..." # fully in-process RAG (needs [flag])
```

---

## How to compile and install xaiurag

This section covers compiling the library, installing the two front ends, and
**configuring xaiurag for each hardware type and the models it supports**.

### Step 1 — Install build prerequisites

Only **libcurl** is a hard dependency (for the network providers); the store has
no database dependency. For the Python module you also need Python dev headers
and pybind11. See the full matrix in
[Prerequisites & supported environments](#prerequisites--supported-environments).

```bash
# Ubuntu / WSL2
sudo apt-get update
sudo apt-get install -y cmake g++ make libcurl4-openssl-dev pkg-config \
    python3-dev python3-pip
pip3 install --break-system-packages pybind11

# macOS (Homebrew)
brew install cmake curl pybind11 python
```

| Platform | Compiler | Vector SIMD |
|---|---|---|
| Linux x86-64 / WSL2 | GCC ≥ 9 or Clang ≥ 10 | AVX2+FMA (auto) |
| Linux ARM64 | GCC/Clang | scalar fallback |
| macOS (Intel / Apple Silicon) | Clang | AVX2 on Intel, scalar on ARM |
| Windows (native) | MSVC 2019+ | AVX2+FMA (auto) |

### Step 2 — Compile & install

**C++ library (+ examples):**

```bash
cmake -S . -B build -DXAIURAG_BUILD_PYTHON=OFF
cmake --build build -j$(nproc)
# optional: install headers + static lib system-wide
cmake --install build --prefix /usr/local        # or your prefix
```

Build options: `-DXAIURAG_BUILD_TESTS=ON|OFF`,
`-DXAIURAG_BUILD_EXAMPLES=ON|OFF`, `-DXAIURAG_BUILD_PYTHON=ON|OFF`.

**Python module (pip):**

```bash
pip install .                 # builds the wheel via scikit-build-core
pip install ".[flag]"         # + in-process local models (FlagEmbedding, torch)

# verify
python -c "import xaiurag; print(xaiurag.__version__, xaiurag.Client(':memory:').backend_version())"
```

**One-shot (WSL2 reference):**

```powershell
wsl -d Ubuntu -e bash -lc "cd /mnt/e/xaiurag/xaiurag && ./build_wsl.sh"
```

### Step 3 — Configure for your hardware & models

xaiurag runs the heavy models (embeddings, reranking, chat) either **remotely**,
on a **local server**, or **in-process**. Pick the row matching your setup:

| Scenario | Hardware | What to install / run | How to configure |
|---|---|---|---|
| **Offline / tests** | any CPU | nothing extra | default — built-in `LocalEmbedder`, no network |
| **Remote services** | models on another host/GPU | — | set `[embeddings]/[rerank]/[chat]` URLs in [`src/xaiurag.ini`](src/xaiurag.ini) |
| **Local server — V100** | NVIDIA Tesla V100 16 GB | run [`extra/server/infinity-nvidia-v100/`](extra/server/infinity-nvidia-v100/) (`installa-bge-m3-mxbai-rerank.sh` → `bge-m3-mxbai-rerank-serve.sh`) | `export XAIURAG_USE_LOCAL=1` (fp16, large batch) |
| **Local server — RTX** | NVIDIA RTX (Ampere/Ada) | run [`extra/server/infinity-nvidia-rtx/`](extra/server/infinity-nvidia-rtx/) | `export XAIURAG_USE_LOCAL=1` (bf16; batch per VRAM) |
| **Local server — A100/H100** | NVIDIA A100 / H100 | run [`extra/server/infinity-nvidia-a100-h100/`](extra/server/infinity-nvidia-a100-h100/) | `export XAIURAG_USE_LOCAL=1` (bf16, large batch) |
| **Local server — CPU** | any CPU | run [`extra/server/infinity-cpu/`](extra/server/infinity-cpu/) | `export XAIURAG_USE_LOCAL=1` (fp32, CPU) |
| **In-process — GPU** | any CUDA GPU | `pip install ".[flag]"` | `FlagEmbedder(..., use_fp16=True)` |
| **In-process — CPU only** | any CPU | `pip install ".[flag]"` | `FlagEmbedder(..., use_fp16=False)` |

**Supported models (defaults):**

| Role | Model | Where |
|---|---|---|
| Embeddings | `BAAI/bge-m3` (1024-dim) | remote `:8001`, local Infinity `:7997`, or in-process |
| Reranker | `mixedbread-ai/mxbai-rerank-xsmall-v1` (server) · `BAAI/bge-reranker-v2-m3` (in-process) | remote `:8002`, local Infinity `:7997`, or in-process |
| Chat (RAG) | `Qwen/Qwen3-8B` (remote) · `Qwen/Qwen2.5-3B-Instruct` (`[chat.local]`) | remote `:8000`, local vLLM `:8000` |

**The local switch.** `XAIURAG_USE_LOCAL=1` moves embeddings, reranking **and**
chat to the self-hosted profiles (`<default>-local`, `[rerank.local]`,
`[chat.local]`) in one go. Precedence is *INI file < `XAIURAG_USE_LOCAL` <
per-field env override*, so you can still redirect any single endpoint:

```bash
export XAIURAG_USE_LOCAL=1
export XAIURAG_RERANK_BASE_URL=http://gpu-box:7997   # override just the reranker
```

GPU tuning (batch size, dtype, VRAM budget) per card lives in each profile's
`profilo.env` and README under [`extra/server/`](extra/server/); the
in-process CPU/GPU choice is the `use_fp16` flag (see
[In-process inference & local models](#in-process-inference--local-models)).

### Step 4 — Verify

```bash
cd build && ctest --output-on-failure          # C++ tests
python python/tests/test_python.py             # Python tests
./build/demo                                    # offline smoke test
```

---

## Architecture: what comes from where

| Concern | Source of the idea | In xaiurag |
|---|---|---|
| Persistence | SQLite's single-file model | `BinaryStore` — **custom append-only binary file-store in `src/binary_store.cpp`**; no SQL, no SQLite |
| Exact search | pgvector brute scan | `BruteForceIndex` — exact full scan (default) |
| ANN search | pgvector HNSW | `HnswIndex` — standalone C++ HNSW (M=16, ef_construction=200, ef_search=40, `-log(u)·mL` levels), no PostgreSQL |
| Distance | pgvector | cosine / L2 / inner product / `cosine_normalized` |
| Embeddings | external | OpenAI-compatible `/embeddings` service |
| Reranking | external | OpenAI-compatible `/rerank` service |

Vectors are embedded via the external service and appended to a **custom binary
file** as length-prefixed records (stores, files, chunks with their raw
`float32` vectors, batches; deletes are tombstones). On open, the file is
scanned once and the in-RAM indexes (and the chosen `VectorIndex`) are rebuilt
from it, so state survives process restarts. A torn tail from a crash mid-append
is detected and truncated; `Client.vacuum()` (a.k.a. the store's `compact()`)
rewrites the file without tombstones. The knowledge file can be inspected with
`Client.stats()`, snapshotted with `Client.backup()`, wiped with
`Client.reset()`, and moved or merged with `Client.export_jsonl()` /
`import_jsonl()` — see the management workflow in the
[C++](doc/xaiurag-refs-cpp.md#semantic-memory--management-workflow) and
[Python](doc/xaiurag-refs-python.md#semantic-memory--its-management-workflow)
references. The binary-store primitives are a standalone, curl-free static lib
(`xaiurag_store`) with a `xaiurag_store_tool` CLI for file maintenance. There is
**no SQL layer, no SQLite, and no `sqlite-vec`** anywhere in
the build.

---

## API surface (mirrors OpenAI Vector Stores)

| OpenAI Vector Stores | xaiurag C++ | xaiurag Python |
|---|---|---|
| Create / Retrieve / Modify / List / Delete store | `create_store` / `retrieve_store` / `modify_store` / `list_stores` / `delete_store` | same names on `Client` |
| Add / Retrieve / List / Delete file | `add_file` / `retrieve_file` / `list_files` / `delete_file` | same |
| File batches | `create_file_batch` / `retrieve_file_batch` / `list_batch_files` | same |
| Search | `search` | `search` |
| *(xaiurag extra)* Knowledge-file management | `stats` / `vacuum` / `reset` / `backup` / `export_jsonl` / `import_jsonl` | same |

Files are **chunked, embedded, and indexed synchronously** on `add_file` — when
the call returns, the file is `completed` (or `failed` with `last_error`).

### Embeddings

The text→vector step is pluggable via the `Embedder` interface:

- **`LocalEmbedder`** (default): deterministic, offline, dependency-free
  feature-hashing embedder — ideal for tests and reproducible runs. No API key.
- **`OpenAIEmbedder`**: calls an OpenAI-compatible `POST {base_url}/embeddings`
  endpoint (vLLM, Infinity, TEI in OpenAI mode, …).
- **Custom**: implement `Embedder` (C++) or subclass `xaiurag.Embedder`
  (Python). One store = one embedder; its dimension is fixed at store creation.

## Network services & configuration

xaiurag ships **network-backed providers** over OpenAI-compatible HTTP
(libcurl), configured in [`src/xaiurag.ini`](src/xaiurag.ini):

| Role | Class | Default endpoint | Model |
|---|---|---|---|
| Embeddings | `OpenAIEmbedder` | `http://192.168.2.232:8001` (`/embeddings`) | `BAAI/bge-m3` (1024-dim), Infinity |
| Reranker | `RerankClient` | `http://192.168.2.232:8002` (`/rerank`) | `Qwen/Qwen3-Reranker-0.6B`, vLLM |
| Chat (demochat) | `ChatClient` | `http://192.168.2.232:8000/v1` (`/chat/completions`) | `Qwen/Qwen3-8B`, vLLM |

No auth on the local network (`api_key` is optional). Load the config with
`Config::load()` (C++) / `xaiurag.Config.load()` (Python). Resolution order:
the explicit path, `$XAIURAG_CONFIG`, then `./xaiurag.ini` / `./src/xaiurag.ini`,
then built-in offline defaults. The `[index]` section selects the vector index
(`type = brute | hnsw`, `metric = cosine | l2 | ip | cosine_normalized`,
`hnsw_m`, `hnsw_ef_construction`, `hnsw_ef_search`).

Per-field env overrides (no recompile): `XAIURAG_EMBED_BASE_URL`,
`XAIURAG_EMBED_MODEL`, `XAIURAG_EMBED_DIM`, `XAIURAG_CHAT_BASE_URL`,
`XAIURAG_CHAT_MODEL`, `XAIURAG_RERANK_BASE_URL`, `XAIURAG_RERANK_MODEL`,
`XAIURAG_RERANK_PATH`, `XAIURAG_API_KEY`, and `XAIURAG_CONFIG`.

### Local (self-hosted) models — optional

You can run the embedding and reranking models **on your own GPU** instead of the
remote services. The INI ships ready-made local profiles:

| Role | Local model | Local endpoint |
|---|---|---|
| Embeddings | `BAAI/bge-m3` (profile `bge-m3-local`) | `http://localhost:7997` |
| Reranker | `mixedbread-ai/mxbai-rerank-xsmall-v1` (`[rerank.local]`) | `http://localhost:7997` |
| Chat | `Qwen/Qwen2.5-3B-Instruct` (`[chat.local]`) | `http://localhost:8000/v1` |

Flip to local with **one environment variable** — no recompile, no file edit:

```bash
export XAIURAG_USE_LOCAL=1   # use <default>-local embedder + [rerank.local] + [chat.local]
```

Precedence is *file < `XAIURAG_USE_LOCAL` < per-field env overrides*, so you can
still redirect any single endpoint on top. Ready-to-run install + systemd + launch
scripts for a single Infinity server that hosts **both** models (one port) live in
[`extra/server/`](extra/server/), with per-hardware profiles for **NVIDIA V100**,
**RTX** (Ampere/Ada), **A100/H100**, and **CPU-only**:

```bash
cd extra/server/infinity-nvidia-v100     # or -nvidia-rtx / -nvidia-a100-h100 / -cpu
./installa-bge-m3-mxbai-rerank.sh         # venv + infinity-emb (+ torch)
./bge-m3-mxbai-rerank-serve.sh            # serves bge-m3 + mxbai-rerank on :7997
```

Each hardware folder also ships a ready-to-copy
[`xaiurag.ini-example`](extra/server/infinity-nvidia-v100/xaiurag.ini-example)
pre-wired to that folder's local Infinity server (just `cp` it to `xaiurag.ini`
and `export XAIURAG_USE_LOCAL=1`).

There is also a **server-free, in-process** path (load the models directly in
your Python process, CPU or GPU) — see
[In-process inference & local models](#in-process-inference--local-models) below.

### benchmark — brute-force vs HNSW

`benchmark` compares the two indexes on a larger synthetic dataset (clustered,
L2-normalised vectors; queries drawn from the same manifold, as real query
embeddings are). It reports build throughput, query latency, and — since HNSW
is approximate — **recall@k against the exact brute-force results**.

```bash
./build/benchmark [N] [dim] [queries] [k] [metric] [ef_construction]
#   defaults:      50000 256  1000     10  cosine   200
#   metric: cosine | ncosine   (ncosine = cosine_normalized, the fast path)
```

See the **[Performance](#performance)** chapter below for measured numbers and
tuning guidance.

### demochat — Retrieval-Augmented chat

The `demochat` example runs the full RAG pipeline against the three services:
**embed** the question → **KNN search** the store → **rerank** the candidates →
**chat** grounded on the top chunks.

```bash
# C++ (built to ./build/demochat)
./build/demochat "How does xaiurag use WSL2?"
./build/demochat                     # interactive Q&A

# Python
cd python && python3 examples/demochat.py "How does xaiurag use WSL2?"
```

Both read `src/xaiurag.ini`. If an embedding endpoint is unreachable,
ingestion fails loudly; if the reranker or chat endpoint is down, demochat
degrades gracefully (vector order / context-only).

---

## In-process inference & local models

xaiurag can run the embedding and reranking models **on your own host** — with
**CPU or GPU** — in two ways. Full guide: [`extra/`](extra/).

### A. In-process (no server, no HTTP)

The models load **inside your Python process** via BAAI's
[FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding); there is **no HTTP
server and no IPv4 endpoint** in the retrieval path — just function calls. This
is the simplest path for a single app, notebook, or test.

```bash
pip install "xaiurag[flag]"          # optional extra: FlagEmbedding (+ torch)
```

```python
import xaiurag
from xaiurag.local_flag import FlagEmbedder, FlagReranker

# GPU: use_fp16=True; pure CPU: use_fp16=False
emb = FlagEmbedder("BAAI/bge-m3", use_fp16=True)
client = xaiurag.Client("store.db", embedder=emb)         # embeds in-process

rr = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)
order = rr.rerank("a feline that purrs", [h.content for h in hits])  # (idx, score)
```

`FlagEmbedding`/`torch` are an **optional** dependency — the core `xaiurag`
package never imports them. Runnable example:
[`extra/in_process_flag/rag_in_process.py`](extra/in_process_flag/rag_in_process.py)
(auto-detects CUDA → fp16, else CPU → fp32).

### B. Local HTTP server (shared across clients)

A single [Infinity](https://github.com/michaelfeil/infinity) server hosts both
models on one port and speaks the OpenAI-compatible API xaiurag already uses.
Flip to it with `XAIURAG_USE_LOCAL=1` (the `*-local` / `[*.local]` INI profiles).
Ready-to-run, GPU-tuned launch scripts:
[`extra/server/`](extra/server/) — see
[Local (self-hosted) models](#local-self-hosted-models--optional) above.

### CPU / GPU support and tested configurations

Device selection is automatic: AVX2+FMA on CPU for the vector math, and for the
models you choose CPU (fp32) or GPU (fp16/bf16) via the flags above. Both
approaches work on CPU-only hosts and on NVIDIA GPUs.

| Configuration | Approach | Device | Precision | Status |
|---|---|---|---|---|
| xaiurag core + `LocalEmbedder` | built-in | CPU (AVX2+FMA) | fp32 | ✅ tested (C++ & Python suites, this host) |
| Remote OpenAI-compatible services | HTTP | server-side GPU | — | ✅ tested live (`192.168.2.232`, bge-m3 / Qwen reranker / Qwen3-8B) |
| `XAIURAG_USE_LOCAL` switch (embed+rerank+chat) | config | — | — | ✅ tested (endpoints flip correctly; per-field env still wins) |
| In-process `xaiurag.local_flag` (bge-m3 + bge-reranker) | FlagEmbedding | **NVIDIA RTX 3060 Ti 8 GB**, fp16 | fp16 | 🧪 module + wiring tested on this host; see note on the GPU inference run |
| In-process `xaiurag.local_flag` | FlagEmbedding | CPU-only | fp32 | 🧪 supported; set `use_fp16=False` |
| Infinity server (bge-m3 + mxbai-rerank) | HTTP | **NVIDIA V100 16 GB** | fp16 | ⚙️ scripts provided (`extra/server/infinity-nvidia-v100/`) |
| Infinity server (bge-m3 + mxbai-rerank) | HTTP | **NVIDIA RTX** (Ampere/Ada) | bf16 | ⚙️ scripts provided (`extra/server/infinity-nvidia-rtx/`) |
| Infinity server (bge-m3 + mxbai-rerank) | HTTP | **NVIDIA A100 / H100** | bf16 | ⚙️ scripts provided (`extra/server/infinity-nvidia-a100-h100/`) |
| Infinity server (bge-m3 + mxbai-rerank) | HTTP | **CPU-only** | fp32 | ⚙️ scripts provided (`extra/server/infinity-cpu/`) |

> **Note (this host):** development runs under WSL2/Ubuntu on Windows with an
> **NVIDIA RTX 3060 Ti 8 GB** (driver 610.88, CUDA visible in WSL — verified with
> `nvidia-smi`). The `xaiurag` module and the `xaiurag.local_flag` wiring
> (import, lazy load, swappable-with-`RerankClient` shape, missing-dependency
> error) are tested here against the installed package. The **FlagEmbedding GPU
> inference run itself was not completed on this host**: installing `torch`
> (several GB) repeatedly exhausted WSL's tmpfs/`/dev/shm` and destabilised the
> WSL VM. To run it, install on a disk-backed temp dir (`export TMPDIR=$HOME/tmp`
> and ensure `/dev/shm` has room), then: on 8 GB keep the embedder/reranker batch
> modest (the defaults are conservative) to avoid CUDA OOM, and use `use_fp16=True`.

### Disk & memory footprint per installation

What a given deployment costs in **disk** (Python deps + downloaded model
weights) and in **runtime memory** (host RAM, and GPU VRAM when a GPU is used).
The core `xaiurag` package itself is tiny (< 50 MB; only hard dependency is
libcurl) — the weight comes from the optional ML stack and the model weights.

| Installation | Extra Python deps (disk) | Model weights (disk) | Disk total ≈ | Runtime RAM ≈ | GPU VRAM ≈ |
|---|---|---|---|---:|---:|
| **Core only** — built-in `LocalEmbedder`, offline, no models | none | none | **< 50 MB** | ~50–100 MB | — |
| **Remote services** — embeddings/rerank/chat over HTTP (client side) | none | none (weights live on the server) | **< 50 MB** | ~50–100 MB | — |
| **In-process, CPU** — `xaiurag[flag]`, bge-m3 + bge-reranker-v2-m3, fp32 | torch CPU + FlagEmbedding/transformers ≈ **1.5–2.5 GB** | bge-m3 ≈ 2.3 GB + reranker ≈ 2.3 GB = **≈ 4.6 GB** | **≈ 7–8 GB** | **≈ 5–6 GB** (fp32 weights + runtime) | — |
| **In-process, GPU** — `xaiurag[flag]`, bge-m3 + bge-reranker-v2-m3, fp16 | torch CUDA + deps ≈ **5–6 GB** | **≈ 4.6 GB** (same weights) | **≈ 10–11 GB** | ~1–2 GB | **≈ 3–4 GB** (both models fp16 + activations) |
| **Local Infinity server, GPU** — bge-m3 + mxbai-rerank-xsmall, fp16/bf16 | torch CUDA + infinity-emb ≈ **5–7 GB** | bge-m3 ≈ 2.3 GB + mxbai-xsmall ≈ 0.15 GB = **≈ 2.5 GB** | **≈ 8–10 GB** | ~1–2 GB | **≈ 2.5–4 GB** (depends on batch/ctx) |
| **Local Infinity server, CPU** — bge-m3 + mxbai-rerank-xsmall, fp32 | torch CPU + infinity-emb ≈ **1.5–2.5 GB** | **≈ 2.5 GB** (same weights) | **≈ 4–5 GB** | **≈ 4–5 GB** (fp32 weights + runtime) | — |

> **How to read this.** Figures are **indicative order-of-magnitude** sizes, not
> guarantees — actual numbers vary with OS, Python version, the exact `torch`
> build, HF cache layout and batch/context settings. Disk includes the installed
> dependencies **plus** the downloaded weights (cached once under `HF_HOME` and
> reused across restarts). A model's **fp16** footprint in memory is roughly
> **half** its fp32 disk size. The two in-process rows load **both** an embedder
> and a reranker; if you only need embeddings, drop the reranker (~2.3 GB disk
> and its share of memory). `torch` installed into a venv routinely exceeds its
> download size — see the install caveat above about WSL tmpfs/`/dev/shm`.
>
> Sizes above are drawn from the published model cards:
> [bge-m3](https://huggingface.co/BAAI/bge-m3/tree/main) (~2.27 GB safetensors),
> [mxbai-rerank-xsmall-v1](https://huggingface.co/mixedbread-ai/mxbai-rerank-xsmall-v1/tree/main)
> (70 M params, ~142 MB), and typical CUDA-`torch` venv footprints reported by
> the [PyTorch community](https://discuss.pytorch.org/t/pytorch-install-is-that-large-5-gbs/213629).

---

## Performance

All numbers below are single-core, x86-64 with **AVX2+FMA**, clustered
L2-normalised synthetic vectors, queries drawn from the data manifold (as real
query embeddings are). Reproduce with `./build/benchmark`.

### 1. Index choice: brute-force vs HNSW

Brute-force is **exact** and scales linearly with N; HNSW is **approximate** and
near-constant per query, so its advantage grows with the dataset.

*N = 20 000, dim = 256, k = 10, cosine:*

| index | ef_search | recall@10 | mean latency | QPS | speedup |
|---|---|---|---|---|---|
| brute-force | — | 1.000 (exact) | 1.87 ms | 535 | 1× |
| hnsw | 10 | 0.838 | 0.07 ms | 13 488 | 25× |
| hnsw | 40 | 0.985 | 0.15 ms | 6 740 | 13× |
| hnsw | 160 | 0.998 | 0.16 ms | 6 441 | 12× |

*N = 100 000, dim = 256, `cosine_normalized`:*

| index | ef_search | recall@10 | mean latency | speedup vs brute |
|---|---|---|---|---|
| brute-force | — | 1.000 (exact) | 7.4 ms | 1× |
| hnsw | 40 | 0.972 | 0.12 ms | **64×** |

The HNSW speedup roughly quintupled (13× → 64×) going from 20k to 100k, exactly
because brute-force cost grew 5× while HNSW stayed flat. `ef_search` tunes the
recall/latency trade-off at query time (higher ef → higher recall, lower QPS).

### 2. SIMD distance kernels

The L2 / inner-product / cosine kernels use **AVX2+FMA**, selected at runtime via
CPUID (scalar fallback otherwise and for odd tails). Both build and search are
distance-bound, so both benefit. At N = 20 000 the HNSW build dropped from
**~39 s (scalar) to ~7 s — 5.7×** at identical recall. `simd_enabled()` reports
the active kernel.

### 3. Assume-normalized cosine (`cosine_normalized`)

When embeddings are unit-length (bge-m3 is, and it's the default here), set
`metric = cosine_normalized`. Cosine distance reduces to `1 - dot(a,b)` — one
dot product instead of three — and the store L2-normalizes on ingest/query so
it stays correct even for custom embedders. Measured (N = 20 000, dim = 256,
AVX2+FMA): HNSW build **7.1 s → 3.9 s** (1.84×), brute-force query
**1.36 ms → 0.89 ms**, at identical recall. Combined with SIMD, the HNSW build
is **~10× faster** than the original scalar full-cosine path.

### 4. ef_construction: build cost vs reachable recall

`ef_construction` is a **build-time** parameter: it widens the candidate list
while wiring each node into the graph, raising the recall ceiling that
`ef_search` can later reach. Higher value → slower build, better graph.

*N = 100 000, dim = 256, `cosine_normalized`:*

| ef_construction | build time | recall@10 (ef_search=40) | recall@10 (ef_search=160) |
|---|---|---|---|
| 64 | ~22 s | 0.986 | 0.986 (saturates) |
| 200 | ~38 s | 0.992 | 1.000 |

`efc = 64` plateaus around 0.986 no matter how high `ef_search` goes; `efc = 200`
reaches 1.000 with equal-or-faster queries, for a 1.7× one-time build cost. The
shipped default is therefore **`hnsw_ef_construction = 200`**.

### Quick guidance

- **≤ ~50 k vectors:** `type = brute`. Exact, zero tuning, ~2 ms/query.
- **~50 k – 200 k:** `type = hnsw`, `ef_construction = 200`, tune `ef_search`
  (40 is a good start; raise for recall, lower for QPS).
- **Always, if embeddings are unit-length:** `metric = cosine_normalized`.

See the next section for graphs **larger than 200 k**.

---

## Configuring large graphs (> 200 k vectors)

Beyond ~200 k vectors, brute-force latency grows past the ~15 ms/query mark and
HNSW becomes the clear default. Recommended starting `[index]` section:

```ini
[index]
type                 = hnsw
metric               = cosine_normalized   ; if embeddings are unit-length (bge-m3 is)
hnsw_m               = 16                   ; 24–32 for >1 M or high intrinsic dimension
hnsw_ef_construction = 200                  ; 256–400 if recall@k must approach 1.0
hnsw_ef_search       = 64                   ; raise for recall, lower for QPS
```

**Memory.** Everything is held in RAM once a store is opened. Budget roughly:

- **vectors:** `N × dim × 4 bytes` (e.g. 1 M × 1024-dim ≈ **4.1 GB**),
- **HNSW graph:** `≈ N × M × 2 × 8 bytes` for neighbour links at layer 0
  (M = 16 → ~256 bytes/node → ~256 MB at 1 M), plus upper layers (small).

If the working set exceeds RAM, shard across multiple stores (one `Client` and
binary file each) and query them in parallel, then merge by score — xaiurag
imposes no cross-store coupling.

**Build time.** HNSW build is `O(N · ef_construction · log N)` distance ops and
single-threaded here. Extrapolating the 100 k/efc=200 figure (~38 s), expect
**~7–8 min per 1 M vectors** at `efc = 200`, dim 256. To keep builds cheap:

- build **once** and rely on persistence — the graph is rebuilt from the binary
  file on open, not re-learned, so restarts are a fast linear scan, not a rebuild;
- ingest in **file batches** (`create_file_batch`) rather than many `add_file`
  calls, to amortize per-call overhead;
- keep `metric = cosine_normalized` and AVX2 on — together they cut build time
  by ~10× (see Performance §2–3);
- raise `ef_construction` only as far as your recall target needs (the
  64→200 table shows the plateau); `M` above 32 rarely pays off below ~10 M.

**Recall tuning.** `ef_construction` sets the ceiling, `ef_search` approaches it
at query time. For > 200 k, start `ef_search = 64` and measure recall@k against a
brute-force sample (run `benchmark` at your N/dim); increase `ef_search` in steps
of 32 until recall meets target, then stop — higher ef only costs latency.

**Tombstones & compaction.** Deletes are appended as tombstones; heavy churn
grows the file and lengthens the open-time scan. Call `compact()` after large
deletions to rewrite the file without dead records and shrink reopen time.

---

## Prerequisites & supported environments

xaiurag is self-contained: persistence is its own binary store
(`src/binary_store.cpp`), so **no database library** is needed. The only hard
build dependency is **libcurl** (for the network providers); for the Python
module you also need Python dev headers and **pybind11**.

### Build-time requirements

| Tool | Minimum | Notes |
|---|---|---|
| C++ compiler | C++17 | GCC ≥ 9 or Clang ≥ 10; MSVC 2019+ on Windows |
| CMake | ≥ 3.16 | plus a generator (`make`, `ninja`, or MSBuild) |
| libcurl | any recent | `libcurl4-openssl-dev` on Debian/Ubuntu |
| Python (optional) | ≥ 3.9 | `python3-dev` + `pip` |
| pybind11 (optional) | ≥ 2.11 | fetched automatically by the wheel build |

### Runtime requirements

- **Store only** (create/add/search): nothing but the compiled library — pure
  local CPU, no network, no GPU. The default `LocalEmbedder` is offline.
- **With real embeddings/rerank/chat**: reachable OpenAI-compatible HTTP
  endpoints (see [Network services](#network-services--configuration)).
- **SIMD**: AVX2+FMA is used automatically when the CPU supports it; otherwise a
  scalar fallback runs. No build flag or runtime action required.

### Supported platforms

| Platform | Status | How |
|---|---|---|
| **Linux (x86-64)** | ✅ primary — developed & tested | native `cmake`/`make`; AVX2 kernels active |
| **WSL2 / Ubuntu on Windows** | ✅ primary — the reference dev setup | build inside WSL, Windows drives under `/mnt` |
| **Linux (ARM64)** | ✅ builds & runs | scalar distance path (AVX2 is x86-only) |
| **macOS** | ✅ expected to build | Clang + libcurl via Homebrew; scalar path on Apple Silicon |
| **Windows (native MSVC)** | ⚙️ library builds | link `libcurl`; examples/scripts assume a POSIX shell |

> The provided `build_wsl.sh` targets the WSL2/Ubuntu reference setup.
> On other platforms use the plain `cmake` commands below.

### Install dependencies (Ubuntu / WSL2)

```bash
sudo apt-get update
sudo apt-get install -y cmake g++ make libcurl4-openssl-dev pkg-config \
    python3-dev python3-pip
pip3 install --break-system-packages pybind11
```

macOS (Homebrew):

```bash
brew install cmake curl pybind11 python
```

---

## Build & test

### One-shot (WSL2/Ubuntu reference)

From Windows PowerShell, everything runs inside WSL:

```powershell
wsl -d Ubuntu -e bash -lc "cd /mnt/e/xaiurag/xaiurag && ./build_wsl.sh"
```

`build_wsl.sh` configures, builds the **core library, the three example
executables, and the Python module**, then runs the C++ and Python test suites.

### Step by step (any platform)

```bash
cmake -S . -B build -DXAIURAG_BUILD_PYTHON=ON
cmake --build build -j$(nproc)          # builds libxaiurag_store + libxaiurag + demo/demochat/benchmark/xaiurag_store_tool (+ _xaiurag)

cd build && ctest --output-on-failure   # C++ tests
./demo                                   # offline C++ example — runs immediately
cd ..
```

The **examples are compiled from the same tree as the library sources**, so a
single build yields runnable binaries (`build/demo`, `build/demochat`,
`build/benchmark`) for an immediate smoke test of the functionality.

Build options (all default as shown):
`-DXAIURAG_BUILD_TESTS=ON`, `-DXAIURAG_BUILD_EXAMPLES=ON`,
`-DXAIURAG_BUILD_PYTHON=OFF`.

### Python module (pip-installable)

```bash
# editable/normal install straight from the repo:
pip install .
# or build a wheel and install it:
pip wheel . --no-deps -w dist && pip install dist/xaiurag-*.whl

python3 -c "import xaiurag; print(xaiurag.__version__, xaiurag.Client(':memory:').backend_version())"
python3 python/tests/test_python.py      # Python test suite
```

The wheel bundles the compiled `_xaiurag` module **and** the default
`xaiurag.ini`, so `import xaiurag` works with sensible defaults and no SQL/DB
runtime dependency.

---

## C++ usage

```cpp
#include "xaiurag/xaiurag.hpp"
using namespace xaiurag;

Client client("store.db");                 // or ":memory:"

CreateStoreOptions cs; cs.name = "docs";
VectorStore vs = client.create_store(cs);

AddFileOptions f;
f.filename = "cats.txt";
f.content  = "Cats are domesticated felines; a cat purrs and hunts mice.";
f.metadata = {{"topic", "animals"}};
client.add_file(vs.id, f);                 // synchronous: chunk+embed+index

SearchOptions so; so.query = "a feline that purrs"; so.max_results = 5;
for (const auto& hit : client.search(vs.id, so))
    printf("%.3f  %s\n", hit.score, hit.filename.c_str());
```

Link against the static library:

```cmake
add_subdirectory(xaiurag)      # this repo
target_link_libraries(myapp PRIVATE xaiurag)
```

Full C++ reference with examples: [`doc/xaiurag-refs-cpp.md`](doc/xaiurag-refs-cpp.md).

## Python usage

```python
import xaiurag

client = xaiurag.Client("store.db")                     # or ":memory:"
vs = client.create_store(name="docs", metadata={"team": "research"})

client.add_file(vs.id, filename="cats.txt",
                content="Cats are felines; a cat purrs and hunts mice.",
                metadata={"topic": "animals"})

# file batch
client.create_file_batch(vs.id, [
    {"filename": "a.txt", "content": "...", "metadata": {"k": "v"}},
    {"filename": "b.txt", "content": "..."},
])

for hit in client.search(vs.id, "a feline that purrs", max_results=5,
                         metadata_filter={"topic": "animals"}):
    print(f"{hit.score:.3f}  {hit.filename}: {hit.content[:50]}")
```

Custom embedder (real provider):

```python
class OpenAIEmbedder(xaiurag.Embedder):
    def dimension(self): return 1536
    def model(self): return "text-embedding-3-small"
    def embed(self, texts):
        resp = openai_client.embeddings.create(model=self.model(), input=texts)
        return [d.embedding for d in resp.data]

client = xaiurag.Client("store.db", embedder=OpenAIEmbedder())
```

Install as a pip package (scikit-build-core builds the wheel):

```bash
pip install .                 # from the repo root
# on a PEP 668 "externally managed" system (e.g. system Python on Ubuntu):
pip3 install --break-system-packages .
```

Full Python reference with examples: [`doc/xaiurag-refs-python.md`](doc/xaiurag-refs-python.md).

---

## Semantics & notes

- **Scores** are a similarity where higher = closer, derived from the chosen
  metric: cosine similarity for `cosine` and `cosine_normalized`, `1/(1+d)` for
  `l2`, the dot product for `ip`.
- **Index** is selected per `Client` via `ClientOptions`/the `[index]` INI
  section: `brute` (exact) or `hnsw` (approximate, pgvector-style).
- **Persistence**: records (stores, files, chunks with raw `float32` vectors,
  batches) are appended to a custom binary file; on open the file is scanned
  once and the in-memory indexes are rebuilt, so state survives restarts. No SQL
  is exposed. `compact()` reclaims space from tombstoned deletes.
- **Metadata** is a flat `str → str` map, usable as an exact-match
  `metadata_filter` in `search`.
- **Thread-safety**: a `Client` is not thread-safe. Use one per thread or
  serialise access.
- **Pagination**: `list_*` accept `limit` and an `after` cursor (an id).

---

## Repository layout

```
xaiurag/
├── include/xaiurag/
│   ├── xaiurag.hpp              # public C++ API (stores, files, search)
│   ├── vector_index.hpp        # BruteForceIndex + HnswIndex interfaces
│   ├── binary_store.hpp        # append-only binary store interface
│   ├── providers.hpp           # OpenAIEmbedder, ChatClient, RerankClient
│   └── config.hpp              # Config loader (INI)
├── src/
│   ├── xaiurag.cpp             # core API over the binary store
│   ├── binary_store.cpp        # custom append-only binary file-store
│   ├── vector_index.cpp        # brute-force + pgvector-style HNSW (AVX2)
│   ├── providers.cpp           # libcurl OpenAI-compatible providers
│   ├── config.cpp              # INI config + env overrides
│   ├── xaiurag.ini             # endpoint + index configuration (the component config)
│   └── tests/test_xaiurag.cpp  # C++ tests (no framework)
├── doc/
│   ├── xaiurag-setup.md           # setup: embedding/reranking connectors (injection vs autogen)
│   ├── xaiurag-internals.md       # architecture & internals
│   ├── xaiurag-refs-cpp.md        # C++ API reference
│   └── xaiurag-refs-python.md     # Python API reference
├── python/
│   ├── bindings.cpp            # pybind11 wrapper
│   ├── CMakeLists.txt          # builds the _xaiurag module
│   ├── xaiurag/__init__.py     # Python package
│   ├── examples/demochat.py    # Python RAG chat
│   └── tests/test_python.py
├── examples/
│   ├── demo.cpp                # core API demo (offline)
│   ├── demochat.cpp            # RAG chat (embed→search→rerank→chat)
│   └── benchmark.cpp           # brute-force vs HNSW recall/latency
├── extra/
│   ├── server/                 # self-hosted Infinity servers (bge-m3 + mxbai-rerank)
│   │   ├── infinity-nvidia-v100/      #   installa/serve/servizi + README (fp16)
│   │   ├── infinity-nvidia-rtx/       #   Ampere/Ada (bf16)
│   │   ├── infinity-nvidia-a100-h100/ #   datacenter (bf16, big batch)
│   │   └── infinity-cpu/              #   CPU-only (fp32)
│   │       (each sub: installa/serve/servizi + README + xaiurag.ini-example)
│   └── in_process_flag/        # in-process models via FlagEmbedding (no server)
│       └── rag_in_process.py   #   fully in-process RAG example
├── build_wsl.sh         # one-shot WSL2 build + test driver (root)
├── CMakeLists.txt
├── pyproject.toml              # pip-installable Python package
└── LICENSE                     # public-domain dedication
```

---

## Developers & contact

xaiurag is developed and maintained by the **development team of
Sebyone S.r.l.** For questions, bug reports, or contributions, contact:

**developers@sebyone.it**

## License

**Public domain.** xaiurag is dedicated to the public domain by its developers
(Sebyone S.r.l.), in the spirit of its lineage — SQLite is itself public domain.
See [`LICENSE`](LICENSE) for the full dedication (CC0 1.0 for a formal,
jurisdiction-independent statement). You may use, copy, modify, and distribute it
for any purpose, with no warranty.

Provenance: persistence is a custom append-only binary store written from
scratch (no SQLite, no SQL); the vector indexes are a standalone C++
reimplementation of pgvector's algorithms (pgvector itself is under the
PostgreSQL License), with no PostgreSQL code or dependency. No SQL interface is
exposed.

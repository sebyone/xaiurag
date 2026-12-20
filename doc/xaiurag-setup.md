# xaiurag — setup: wiring the embedding & reranking connectors

How to connect xaiurag to its embedding and reranking models. xaiurag is
**self-contained** for storage and indexing, but the models that turn text into
vectors (embedding) and that re-order search hits (reranking) are **pluggable
connectors**. There are two ways to supply each, and they can be mixed:

- **Injection** — you build the connector object and hand it to the `Client`.
- **Autogen (from config)** — xaiurag builds the connector for you from a profile
  in `xaiurag.ini` (or environment overrides), so the caller passes *no* model
  object at all.

Both reach the same OpenAI-compatible HTTP services (`/embeddings`, `/rerank`);
autogen is just injection where the factory is `Config`. This document covers
both paths for the **embedder** (required) and the **reranker** (optional), in
C++ and Python.

- [Quick reference](#quick-reference)
- [The embedder (required)](#the-embedder-required)
  - [Autogen from config](#embedder-autogen-from-config)
  - [Injection](#embedder-injection)
  - [The offline `LocalEmbedder`](#the-offline-localembedder)
- [The reranker (optional)](#the-reranker-optional)
  - [Autogen from config](#reranker-autogen-from-config)
  - [Injection](#reranker-injection)
  - [Disabling the reranker](#disabling-the-reranker)
- [Config file & environment](#config-file--environment)
- [In-process (no server) models](#in-process-no-server-models)
- [Checklist](#checklist)

---

## Quick reference

| Connector | Required? | Injection | Autogen (from config) | Where it runs |
|---|---|---|---|---|
| **Embedder** | yes (falls back to `LocalEmbedder`) | `Client(db, embedder, …)` | `Config::make_embedder()` → pass to `Client` | inside `add_file` / `search` |
| **Reranker** | no (off by default) | `client.set_reranker(rr)` | `Config::make_rerank_client()` → `set_reranker` | inside `search`, after the vector stage |

Rule of thumb: **pass the object to inject, or leave it out and let `Config` build
it**. With neither an injected embedder nor an embedding profile, the store uses
the deterministic offline `LocalEmbedder`. With no reranker, `search` returns pure
vector-similarity order.

---

## The embedder (required)

Every store needs an embedder: `add_file` embeds the chunks, `search` embeds the
query. The vector **dimension must match** across the embedder, the stored
vectors and the index — switching models on a populated store is not supported
(re-ingest into a fresh store instead).

### Embedder: autogen from config

Let `Config` build the embedder from the active profile in `xaiurag.ini`
(`[embeddings]` `default = …`, see [Config file & environment](#config-file--environment)):

```cpp
#include "xaiurag/config.hpp"
using namespace xaiurag;

Config cfg = Config::load();                       // xaiurag.ini (+ env)
auto embedder = cfg.make_embedder();               // the default profile
Client client("store.db", embedder, cfg.index);    // index strategy from [index]

// or the one-liner that does both:
auto client2 = cfg.open_client("store.db");
```

```python
import xaiurag
cfg = xaiurag.Config.load()                         # xaiurag.ini (+ env)
emb = cfg.make_embedder()                           # default profile
client = xaiurag.Client("store.db", emb, cfg.index)
```

`make_embedder(name)` picks a named profile; `make_embedder()` uses the default.
A profile whose `base_url` is empty yields the offline `LocalEmbedder` (below).

### Embedder: injection

Build the connector yourself and pass it to the `Client`. Use this when the
endpoint is decided by *your* app's configuration rather than `xaiurag.ini`:

```cpp
#include "xaiurag/providers.hpp"
using namespace xaiurag;

EndpointConfig ep;
ep.base_url = "http://192.168.2.232:8001";   // OpenAI-compatible /embeddings
ep.model    = "BAAI/bge-m3";
ep.api_key  = "";                             // if the server needs one
ep.timeout_seconds = 30;
auto embedder = std::make_shared<OpenAIEmbedder>(ep, /*dimension=*/1024);

Client client("store.db", embedder);          // injected
```

```python
import xaiurag
ep  = xaiurag.EndpointConfig("http://192.168.2.232:8001", "BAAI/bge-m3", "", 30)
emb = xaiurag.OpenAIEmbedder(ep, 1024)        # dimension must match the model
client = xaiurag.Client("store.db", emb)
```

You may also inject a **custom** embedder by subclassing `Embedder` (C++) /
`xaiurag.Embedder` (Python, pybind11 trampoline): implement `embed`, `dimension`,
`model`. This is how an app plugs in its own model (e.g. an in-process one).

### The offline `LocalEmbedder`

With **no** injected embedder and **no** endpoint (`base_url` empty, or just
`Client("store.db")`), the store uses `LocalEmbedder(dim)`: a deterministic,
offline, hash-based embedder. It needs no network and is ideal for tests and
smoke runs, but it is **not semantic** — do not use it for real retrieval quality.

```cpp
Client client("store.db");                    // => LocalEmbedder(256)
```

---

## The reranker (optional)

A reranker reads each `(query, candidate)` pair and scores relevance directly,
sharpening the top results beyond vector similarity. In xaiurag ≥ 0.9.0 the
reranker lives **inside the engine**: attach it to the `Client` and `search`
fetches a wider candidate set, re-orders it, and returns the top `max_results`.
Callers never re-rank above the store.

### Reranker: autogen from config

```cpp
Config cfg = Config::load();
client.set_reranker(cfg.make_rerank_client());   // from the [rerank] profile
```

```python
cfg = xaiurag.Config.load()
client.set_reranker(cfg.make_rerank_client())    # from [rerank]
```

`make_rerank_client()` reads the `[rerank]` section (`base_url`, `model`, `path`,
`api_key`). It returns a `RerankClient` ready to attach.

### Reranker: injection

```cpp
EndpointConfig ep;
ep.base_url = "http://192.168.2.232:8002";       // OpenAI-style /rerank
ep.model    = "Qwen/Qwen3-Reranker-0.6B";
auto rr = std::make_shared<RerankClient>(ep, "/rerank");
client.set_reranker(rr);
```

```python
ep = xaiurag.EndpointConfig("http://192.168.2.232:8002", "Qwen/Qwen3-Reranker-0.6B", "", 30)
client.set_reranker(xaiurag.RerankClient(ep, "/rerank"))
```

After `set_reranker`, `client.has_reranker()` returns `true` and `search`
re-orders its hits; the hit `score` becomes the rerank score. `metadata_filter`
and `score_threshold` still apply at the vector stage.

### Disabling the reranker

The reranker is **off by default** — do nothing and `search` returns vector
order. To detach one already set:

```cpp
client.set_reranker(nullptr);                    // has_reranker() => false
```

```python
client.set_reranker(None)
```

---

## Config file & environment

`Config::load(path)` resolves, in order: the explicit `path`, `$XAIURAG_CONFIG`,
then `./xaiurag.ini`, `./src/xaiurag.ini`, `../src/xaiurag.ini`. A missing file is
fine — built-in defaults apply. The shipped `src/xaiurag.ini` documents every
section; the key ones for connectors:

```ini
[embeddings]
default = bge-m3                 # which profile make_embedder() uses

[embeddings.bge-m3]             # one profile per named model
base_url = http://192.168.2.232:8001
model = BAAI/bge-m3
dimension = 1024                # MUST match the model and the store
timeout_seconds = 30
api_key =

[embeddings.local]             # base_url empty => offline LocalEmbedder
base_url =
model = xaiurag-local-hash-v1
dimension = 256

[rerank]                        # make_rerank_client() reads this
base_url = http://192.168.2.232:8002
path = /rerank
model = Qwen/Qwen3-Reranker-0.6B
timeout_seconds = 30
api_key =
```

**Environment overrides** (highest precedence — INI < `XAIURAG_USE_LOCAL` <
per-field env):

| Variable | Overrides |
|---|---|
| `XAIURAG_CONFIG` | path to the INI file |
| `XAIURAG_USE_LOCAL=1` | switch embeddings + rerank + chat to the `*-local` / `[rerank.local]` profiles (self-hosted), no recompile |
| `XAIURAG_EMBED_BASE_URL`, `XAIURAG_EMBED_MODEL`, `XAIURAG_EMBED_DIM` | the active embedder profile |
| `XAIURAG_RERANK_BASE_URL`, `XAIURAG_RERANK_MODEL`, `XAIURAG_RERANK_PATH` | the rerank profile |
| `XAIURAG_API_KEY` | api_key for the services (if unset per-profile) |

---

## In-process (no server) models

For deployments without an HTTP server, `python/xaiurag/local_flag.py` provides
`FlagEmbedder` / `FlagReranker` (FlagEmbedding on torch), loaded in-process. They
implement the same `Embedder` / reranker shapes and are injected the same way;
`XAIURAG_USE_LOCAL=1` wires them through the `*-local` profiles. See
[`xaiurag-refs-python.md`](xaiurag-refs-python.md) and `extra/in_process_flag/`.
The deployment scripts for a single local Infinity server (both models) live in
`extra/server/`, per hardware (V100 / RTX / A100-H100 / CPU).

---

## Checklist

1. **Decide embedding source**: an injected `OpenAIEmbedder`/custom embedder, a
   config profile via `make_embedder()`, or the offline `LocalEmbedder`.
2. **Match the dimension** across embedder, stored vectors and `[index]`.
3. **(Optional) reranking**: build a `RerankClient` (inject) or
   `make_rerank_client()` (autogen) and `set_reranker()`. Leave it out to keep
   pure vector order.
4. **Verify**: `client.backend_version()` and `client.has_reranker()`; run a
   `search` and confirm the order.

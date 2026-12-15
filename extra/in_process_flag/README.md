# In-process local models (FlagEmbedding) — no server, no HTTP

This is the **fully in-process** variant: the embedding and reranking models are
loaded directly into your Python process with BAAI's
[FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding) library and run on
local CPU/GPU. **No HTTP server, no IPv4 endpoint, no OpenAI-compatible API** is
involved in the retrieval path — just Python function calls.

Compared with [`../server/`](../server/) (a local *server* on
`localhost:7997`), this path removes the server entirely: one process, one
import, direct model inference.

| | `extra/server/` | `extra/in_process_flag/` (this) |
|---|---|---|
| Transport | HTTP on `localhost` | none — in-process calls |
| Process model | separate Infinity server | single Python process |
| xaiurag wiring | `OpenAIEmbedder` / `RerankClient` | `xaiurag.local_flag.FlagEmbedder` / `FlagReranker` |
| Best for | sharing models across clients | a single self-contained app, notebooks, tests |

## Install

```bash
pip install "xaiurag[flag]"        # xaiurag + FlagEmbedding (pulls in torch)
# or, if xaiurag is already installed:
pip install FlagEmbedding
```

> FlagEmbedding and torch are **optional** — the core `xaiurag` package does not
> require them. On a pure-CPU machine pass `use_fp16=False`.

## Models

| Role | Model | In-process class |
|---|---|---|
| Embeddings | `BAAI/bge-m3` (1024-dim) | `xaiurag.local_flag.FlagEmbedder` |
| Reranker | `BAAI/bge-reranker-v2-m3` | `xaiurag.local_flag.FlagReranker` |

Weights download from Hugging Face on first use and are cached (set `HF_HOME` to
choose where).

> To run the remote stack's `mixedbread-ai/mxbai-rerank-xsmall-v1` in-process
> instead, it is a CrossEncoder, not a FlagEmbedding model:
> `FlagReranker("mixedbread-ai/mxbai-rerank-xsmall-v1", backend="crossencoder")`
> and `pip install sentence-transformers`.

## Use it

```python
import xaiurag
from xaiurag.local_flag import FlagEmbedder, FlagReranker

# in-process embedder -> plug straight into Client
emb = FlagEmbedder("BAAI/bge-m3", use_fp16=False)      # use_fp16=True on GPU
client = xaiurag.Client("store.db", embedder=emb)

vs = client.create_store(name="docs")
client.add_file(vs.id, filename="a.txt", content="Cats purr and hunt mice.")
hits = client.search(vs.id, "a feline that purrs", max_results=5)

# in-process reranker -> mirrors RerankClient.rerank's (index, score) shape
rr = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=False)
for idx, score in rr.rerank("a feline that purrs", [h.content for h in hits]):
    print(f"{score:+.3f}  {hits[idx].filename}")
```

## Runnable example

[`rag_in_process.py`](rag_in_process.py) — a complete RAG pipeline where
**retrieval and reranking never leave the process**:

```bash
python rag_in_process.py "How does xaiurag store vectors?"
```

The final chat step is optional (it uses `xaiurag.Config` and may call a chat
model); comment it out to stay 100% offline.

A minimal functional check (embed + search + rerank, with assertions) is in
[`smoke_test.py`](smoke_test.py):

```bash
python smoke_test.py        # prints device, timings, and the ranked results
```

## When to prefer which

- **This (in-process)**: a single app/notebook, simplest deployment, no ports to
  manage, lowest latency per call. Each process loads its own copy of the model.
- **`extra/server/` Infinity server**: many clients/processes share one loaded model, or
  you want the models on a different machine/GPU than the app.

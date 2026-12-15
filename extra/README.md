# extra/ — local model deployments for xaiurag

xaiurag delegates embedding and reranking to models you can run **on your own
host**, with CPU or GPU, instead of the remote OpenAI-compatible services. Two
approaches are provided here; pick the one that fits your deployment.

| Approach | Folder | Transport | Process model | Switch |
|---|---|---|---|---|
| **Local HTTP server** | [`server/`](server/) | HTTP on `localhost` | a separate [Infinity](https://github.com/michaelfeil/infinity) server hosts both models | `XAIURAG_USE_LOCAL=1` (uses the `*-local` / `[*.local]` INI profiles) |
| **In-process (no server)** | [`in_process_flag/`](in_process_flag/) | none — direct calls | models loaded inside your Python process via BAAI's FlagEmbedding | `from xaiurag.local_flag import FlagEmbedder, FlagReranker` |

Both run the same families of models:

| Role | Model | Dim |
|---|---|---|
| Embeddings | `BAAI/bge-m3` | 1024 |
| Reranker | `mixedbread-ai/mxbai-rerank-xsmall-v1` (server) / `BAAI/bge-reranker-v2-m3` (in-process) | — |

## Which to choose

- **In-process** ([`in_process_flag/`](in_process_flag/)) — simplest for a single
  app, notebook, or test: no ports, no extra process, lowest per-call latency.
  Each process loads its own copy of the model. Runs on **CPU or GPU**.
- **Local server** ([`server/`](server/)) — one loaded model shared by
  many clients/processes, or models hosted on a different machine/GPU than the
  app. Ships install + systemd + launch scripts tuned per hardware:
  **NVIDIA V100**, **RTX** (Ampere/Ada), **A100/H100**, and **CPU-only**. Each
  folder also ships a `xaiurag.ini-example` wired to its local server.

See [`server/README.md`](server/README.md) and each subfolder's README for
setup, and the repository
[README → In-process inference & local models](../README.md#in-process-inference--local-models)
for the full picture, including the CPU/GPU configurations that have been tested.

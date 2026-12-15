# infinity-nvidia-a100-h100/ — server Infinity su NVIDIA A100 / H100

Installa e serve **embeddings `BAAI/bge-m3`** e **reranking
`mixedbread-ai/mxbai-rerank-xsmall-v1`** con Infinity su GPU **datacenter
NVIDIA A100 (sm_80, 40/80 GB)** o **H100 (sm_90, 80 GB)**, un solo processo, una
sola porta (`7997`).

## Perché questi parametri

| parametro | valore | motivo |
|---|---|---|
| `INF_DTYPE` | `bfloat16` | A100/H100 hanno bf16 nativo. |
| `INF_BATCH_SIZE` | `128` | molta VRAM (40/80 GB) → throughput elevato. Alza ancora se serve. |
| `INF_EMBED_MAX_LENGTH` | `8192` | bge-m3 a contesto pieno senza problemi di memoria. |
| torch | build `cu126` | compatibile con sm_80/sm_90; H100 beneficia di flash-attn (in `infinity-emb[all]`). |

Per servire più GPU o repliche, installa l'unità con `--prefix` diverso su
porte/GPU diverse (`--gpu 1 --port 7998`, ecc.).

## La terna di script

| file | cosa fa |
|---|---|
| [`installa-bge-m3-mxbai-rerank.sh`](installa-bge-m3-mxbai-rerank.sh) | venv `./infinity_env`, torch (`cu126`) + `infinity-emb`, verifica driver/A100/H100 e prova CUDA reale. `--dry-run`, `--help`. |
| [`installa-bge-m3-mxbai-rerank-servizi.sh`](installa-bge-m3-mxbai-rerank-servizi.sh) | unità `xaiurag-[<prefisso>-]infinity.service`. Serve root. |
| [`bge-m3-mxbai-rerank-serve.sh`](bge-m3-mxbai-rerank-serve.sh) | avvio parametrizzato da `INF_*`, default dal [`profilo.env`](profilo.env). |
| [`profilo.env`](profilo.env) | default hardware (bf16, batch 128, ctx 8192). |
| [`xaiurag.ini-example`](xaiurag.ini-example) | config xaiurag pronta per questo server locale: copiala in `xaiurag.ini` ed esporta `XAIURAG_USE_LOCAL=1`. |

## Uso

```bash
sudo apt install -y python3-venv python3-dev build-essential   # una tantum
./installa-bge-m3-mxbai-rerank.sh
./bge-m3-mxbai-rerank-serve.sh                         # porta 7997
# una seconda replica su un'altra GPU:
sudo ./installa-bge-m3-mxbai-rerank-servizi.sh --prefix b --venv ./infinity_env --gpu 1 --port 7998
```

Verifica: `curl -s http://127.0.0.1:7997/v1/models`. Collega xaiurag con
`export XAIURAG_USE_LOCAL=1` (vedi [`../README.md`](../README.md)).

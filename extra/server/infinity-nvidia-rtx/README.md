# infinity-nvidia-rtx/ — server Infinity su NVIDIA GeForce RTX

Installa e serve **embeddings `BAAI/bge-m3`** e **reranking
`mixedbread-ai/mxbai-rerank-xsmall-v1`** con Infinity su una scheda
**NVIDIA GeForce RTX** (Ampere/Ada: da 3060 Ti 8 GB fino a 4090 24 GB), un solo
processo, una sola porta (`7997`).

## Perché questi parametri

| parametro | valore | motivo |
|---|---|---|
| `INF_DTYPE` | `bfloat16` | Ampere/Ada supportano bf16 (robusto). `float16` va comunque bene. |
| `INF_BATCH_SIZE` | `16` | tarato sulle schede da **8 GB** (3060 Ti). Su 3090/4090 (24 GB) alza a 48+. |
| `INF_EMBED_MAX_LENGTH` | `1024` | cap prudente per l'8 GB; alzalo se `nvidia-smi` mostra VRAM libera. |
| torch | build `cu126` | compatibile con Ampere/Ada. |

**VRAM stretta (8 GB).** bge-m3 + mxbai-xsmall + attivazioni devono starci. In
caso di CUDA OOM: abbassa `INF_BATCH_SIZE` (8, poi 4) e `INF_EMBED_MAX_LENGTH`
(512).

## La terna di script

| file | cosa fa |
|---|---|
| [`installa-bge-m3-mxbai-rerank.sh`](installa-bge-m3-mxbai-rerank.sh) | venv `./infinity_env`, torch (`cu126`) + `infinity-emb`, verifica driver/RTX e prova CUDA reale. `--dry-run`, `--help`. |
| [`installa-bge-m3-mxbai-rerank-servizi.sh`](installa-bge-m3-mxbai-rerank-servizi.sh) | unità `xaiurag-[<prefisso>-]infinity.service`. Serve root. |
| [`bge-m3-mxbai-rerank-serve.sh`](bge-m3-mxbai-rerank-serve.sh) | avvio parametrizzato da `INF_*`, default dal [`profilo.env`](profilo.env). |
| [`profilo.env`](profilo.env) | default hardware (bf16, batch 16). |
| [`xaiurag.ini-example`](xaiurag.ini-example) | config xaiurag pronta per questo server locale: copiala in `xaiurag.ini` ed esporta `XAIURAG_USE_LOCAL=1`. |

## Uso

```bash
sudo apt install -y python3-venv python3-dev build-essential   # una tantum
./installa-bge-m3-mxbai-rerank.sh                      # venv + infinity-emb
./bge-m3-mxbai-rerank-serve.sh                         # porta 7997
# memoria stretta:
INF_BATCH_SIZE=8 INF_EMBED_MAX_LENGTH=512 ./bge-m3-mxbai-rerank-serve.sh
# servizio:
sudo ./installa-bge-m3-mxbai-rerank-servizi.sh --venv ./infinity_env --gpu 0 --port 7997
```

Verifica: `curl -s http://127.0.0.1:7997/v1/models`. Collega xaiurag con
`export XAIURAG_USE_LOCAL=1` (vedi [`../README.md`](../README.md)).

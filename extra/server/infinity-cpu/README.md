# infinity-cpu/ — server Infinity su CPU (nessuna GPU)

Installa e serve **embeddings `BAAI/bge-m3`** e **reranking
`mixedbread-ai/mxbai-rerank-xsmall-v1`** con Infinity **solo su CPU**, un solo
processo, una sola porta (`7997`). Utile dove non c'è una GPU (server generici,
CI, sviluppo). È più lento di una GPU ma non richiede driver né CUDA.

## Perché questi parametri

| parametro | valore | motivo |
|---|---|---|
| `INF_DEVICE` | `cpu` | nessuna GPU. |
| `INF_DTYPE` | `float32` | su CPU fp32 è la scelta robusta (niente fp16/bf16 hardware). |
| `INF_BATCH_SIZE` | `8` | la CPU è il collo di bottiglia; batch piccolo. |
| `INF_EMBED_MAX_LENGTH` | `512` | cap prudente per tenere bassa la latenza. |
| `OMP_NUM_THREADS` | (consigliato) | impostalo al numero di **core fisici** per la resa migliore. |

torch è installato nella variante **CPU-only** (index `.../whl/cpu`): nessun
wheel CUDA, download molto più leggero.

## La terna di script

| file | cosa fa |
|---|---|
| [`installa-bge-m3-mxbai-rerank.sh`](installa-bge-m3-mxbai-rerank.sh) | venv `./infinity_env`, torch CPU-only + `infinity-emb`, verifica import. Niente controlli GPU. `--dry-run`, `--help`. |
| [`installa-bge-m3-mxbai-rerank-servizi.sh`](installa-bge-m3-mxbai-rerank-servizi.sh) | unità `xaiurag-[<prefisso>-]infinity.service` (opzione `--threads`). Serve root. |
| [`bge-m3-mxbai-rerank-serve.sh`](bge-m3-mxbai-rerank-serve.sh) | avvio parametrizzato da `INF_*`, default dal [`profilo.env`](profilo.env). |
| [`profilo.env`](profilo.env) | default hardware (cpu, float32, batch 8). |
| [`xaiurag.ini-example`](xaiurag.ini-example) | config xaiurag pronta per questo server locale: copiala in `xaiurag.ini` ed esporta `XAIURAG_USE_LOCAL=1`. |

## Uso

```bash
sudo apt install -y python3-venv python3-dev build-essential   # una tantum
./installa-bge-m3-mxbai-rerank.sh                           # venv + torch CPU + infinity-emb
OMP_NUM_THREADS=8 ./bge-m3-mxbai-rerank-serve.sh            # porta 7997, 8 thread
# servizio (con 8 thread):
sudo ./installa-bge-m3-mxbai-rerank-servizi.sh --venv ./infinity_env --port 7997 --threads 8
```

Verifica: `curl -s http://127.0.0.1:7997/v1/models`. Collega xaiurag con
`export XAIURAG_USE_LOCAL=1` (vedi [`../README.md`](../README.md)).

> Alternativa **senza server** su CPU: l'approccio in-process
> [`../../in_process_flag/`](../../in_process_flag/) (`use_fp16=False`) carica i
> modelli direttamente nel processo Python, senza porte né servizi.

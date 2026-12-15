# extra/server/ — server locali di embeddings e reranking per xaiurag

Script per **installare e servire i modelli di embeddings e reranking** su cui si
appoggia xaiurag, su diverse architetture hardware. Un **unico server
[Infinity](https://github.com/michaelfeil/infinity)** (API OpenAI-compatibile,
quella che xaiurag già parla) espone **entrambi** i modelli su una sola porta.

| ruolo | modello | dim |
|---|---|---|
| embeddings | `BAAI/bge-m3` | 1024 |
| reranking | `mixedbread-ai/mxbai-rerank-xsmall-v1` | — |

Porta predefinita **`7997`** (default di Infinity).

## Architetture hardware

Ogni cartella è una sub a sé, **organizzata in simmetria** (stessa terna di
script): prepara l'ambiente, installa il servizio systemd, avvia il server.

| cartella | hardware | precisione | note |
|---|---|---|---|
| [`infinity-nvidia-v100/`](infinity-nvidia-v100/) | NVIDIA Tesla V100 16 GB | **fp16** | Volta (sm_70): niente bf16 |
| [`infinity-nvidia-rtx/`](infinity-nvidia-rtx/) | NVIDIA RTX (3060 Ti … 4090) | **bf16** | Ampere/Ada; batch tarato sulla VRAM |
| [`infinity-nvidia-a100-h100/`](infinity-nvidia-a100-h100/) | NVIDIA A100 / H100 | **bf16** | datacenter: batch ampio, molta VRAM |
| [`infinity-cpu/`](infinity-cpu/) | solo CPU | **fp32 / int8** | nessuna GPU; ONNX + ottimizzazione |

Ogni cartella hardware include anche un file **`xaiurag.ini-example`** già
configurato per il server Infinity locale che quella cartella installa (stessa
porta 7997, i due modelli): basta copiarlo come `xaiurag.ini` ed esportare
`XAIURAG_USE_LOCAL=1`.

## La terna di script (in ogni cartella hardware)

Simmetrica a `vlm-nvidia-v100/` del progetto `pertineo_agentic`:

| file | cosa fa |
|---|---|
| `installa-bge-m3-mxbai-rerank.sh` | crea un virtualenv dedicato, installa `infinity-emb` (+ torch nella build adatta all'hardware), **verifica i prerequisiti** (driver/GPU dove serve, venv, prova reale), `--dry-run`/`--help`. Non tocca systemd. |
| `installa-bge-m3-mxbai-rerank-servizi.sh` | genera e abilita l'unità systemd `xaiurag-[<prefisso>-]infinity.service`, che lancia `bge-m3-mxbai-rerank-serve.sh`. Richiede root. |
| `bge-m3-mxbai-rerank-serve.sh` | comando d'avvio del server Infinity (entrambi i modelli), parametrizzato da variabili `INF_*` con default tarati sull'hardware. Lo lancia systemd, ma si usa anche a mano. |
| `profilo.env` | i default hardware-specifici (device, dtype, batch) che `bge-m3-mxbai-rerank-serve.sh` carica. |
| `README.md` | note specifiche dell'hardware. |

## Avvio rapido

```bash
cd extra/server/infinity-nvidia-v100           # o -rtx / -a100-h100 / -cpu
./installa-bge-m3-mxbai-rerank.sh                          # venv + infinity-emb (+ torch)
./bge-m3-mxbai-rerank-serve.sh                             # avvio in primo piano, porta 7997
# oppure come servizio:
sudo ./installa-bge-m3-mxbai-rerank-servizi.sh --venv ./infinity_env --port 7997
```

Verifica:

```bash
curl -s http://localhost:7997/v1/models
curl -s http://localhost:7997/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"BAAI/bge-m3","input":["ciao"]}' | head -c 120; echo
curl -s http://localhost:7997/rerank -H 'Content-Type: application/json' \
  -d '{"model":"mixedbread-ai/mxbai-rerank-xsmall-v1","query":"gatto","documents":["un felino","un razzo"]}'
```

## Override comuni

Copia [`servizi.env.example`](servizi.env.example) in `servizi.env` per
sovrascrivere porte/modelli in un punto solo; gli `bge-m3-mxbai-rerank-serve.sh` lo caricano
se presente.

## Collegare xaiurag al server

Il file [`../../src/xaiurag.ini`](../../src/xaiurag.ini) ha già i profili
`[embeddings.bge-m3-local]` e `[rerank.local]` verso `http://localhost:7997`.
Attivali con **una** variabile d'ambiente (nessun ricompilo):

```bash
export XAIURAG_USE_LOCAL=1       # usa embedder *-local + [rerank.local] + [chat.local]
```

Vedi il README del repo → *In-process inference & local models* e
*Network services & configuration*.

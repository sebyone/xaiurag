# infinity-nvidia-v100/ — server Infinity su NVIDIA Tesla V100 16 GB

Installa e serve **embeddings `BAAI/bge-m3`** e **reranking
`mixedbread-ai/mxbai-rerank-xsmall-v1`** con Infinity su una scheda
**NVIDIA Tesla V100 (16 GB, Volta sm_70)**, un solo processo, una sola porta
(`7997`).

## Perché questi parametri

| parametro | valore | motivo |
|---|---|---|
| `INF_DTYPE` | `float16` | Volta ha fp16 ma **non** bf16. |
| `INF_BATCH_SIZE` | `48` | 16 GB reggono bene entrambi i modelli con un batch generoso. |
| `INF_EMBED_MAX_LENGTH` | `2048` | bge-m3 gestisce contesti lunghi; il cap tiene la latenza prevedibile. |
| torch | build `cu126` | compatibile con la V100 (sm_70). |

## La terna di script (simmetrica a `vlm-nvidia-v100/` di pertineo_agentic)

| file | cosa fa |
|---|---|
| [`installa-bge-m3-mxbai-rerank.sh`](installa-bge-m3-mxbai-rerank.sh) | crea il venv `./infinity_env`, installa torch (`cu126`) e `infinity-emb`, **verifica** driver/V100/venv e fa una prova CUDA reale. Non tocca systemd. `--dry-run`, `--help`. |
| [`installa-bge-m3-mxbai-rerank-servizi.sh`](installa-bge-m3-mxbai-rerank-servizi.sh) | genera e abilita l'unità `xaiurag-[<prefisso>-]infinity.service` (lancia `bge-m3-mxbai-rerank-serve.sh`). Serve root. |
| [`bge-m3-mxbai-rerank-serve.sh`](bge-m3-mxbai-rerank-serve.sh) | comando d'avvio, parametrizzato da `INF_*` con default dal [`profilo.env`](profilo.env). |
| [`profilo.env`](profilo.env) | i default hardware (device/dtype/batch) della V100. |
| [`xaiurag.ini-example`](xaiurag.ini-example) | config xaiurag pronta per questo server locale: copiala in `xaiurag.ini` ed esporta `XAIURAG_USE_LOCAL=1`. |

## 1. Prerequisiti di sistema (una tantum, come root)

```bash
# CUDA 12.x — istruzioni ufficiali NVIDIA per la tua distro.
sudo apt update && sudo apt install -y python3-venv python3-dev build-essential
```

## 2. Ambiente

```bash
./installa-bge-m3-mxbai-rerank.sh              # venv in ./infinity_env
./installa-bge-m3-mxbai-rerank.sh --dry-run    # mostra i comandi senza eseguirli
```

## 3. Avvio a mano (prova in primo piano)

```bash
./bge-m3-mxbai-rerank-serve.sh                 # porta 7997, GPU 0
INF_PORT=8080 INF_CUDA_VISIBLE_DEVICES=1 ./bge-m3-mxbai-rerank-serve.sh
```

## 4. Servizio systemd

```bash
sudo ./installa-bge-m3-mxbai-rerank-servizi.sh --venv ./infinity_env --gpu 0 --port 7997
systemctl status xaiurag-infinity
journalctl -u xaiurag-infinity -f
curl -s http://127.0.0.1:7997/v1/models | jq .
```

## Collegare xaiurag

`export XAIURAG_USE_LOCAL=1` (usa i profili `*-local` verso `localhost:7997`).
Vedi [`../README.md`](../README.md).

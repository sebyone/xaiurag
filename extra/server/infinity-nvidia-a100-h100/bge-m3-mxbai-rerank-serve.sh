#!/usr/bin/env bash
# SPDX-License-Identifier: CC0-1.0
# xaiurag — synchronous embedded vector store
# https://github.com/sebyone/xaiurag
#
# Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
#
# Dedicated to the public domain (CC0 1.0); no warranty. See LICENSE at the
# repository root for the full dedication.

# infinity-serve: avvia il server Infinity (embeddings bge-m3 + reranking
# mxbai-rerank-xsmall-v1) su una NVIDIA A100 / H100 (datacenter). È il comando che
# l'unità systemd lancia (vedi installa-bge-m3-mxbai-rerank-servizi.sh), ma si usa anche a
# mano, in primo piano, per una prova.
#
#   extra/server/infinity-nvidia-v100/bge-m3-mxbai-rerank-serve.sh
#
# I default vengono dal profilo.env di questa cartella (device/dtype/batch tarati
# sull A100/H100: --dtype bfloat16, batch ampio). Le variabili INF_* dell'ambiente,
# e un eventuale ../servizi.env, hanno la precedenza.
#
#   INF_VENV              venv creato da installa-bge-m3-mxbai-rerank.sh (default: ./infinity_env)
#   INF_EMBED_MODEL       modello embeddings (default: BAAI/bge-m3)
#   INF_RERANK_MODEL      modello reranking (default: mixedbread-ai/mxbai-rerank-xsmall-v1)
#   INF_HOST              host di ascolto (default: 0.0.0.0)
#   INF_PORT              porta (default: 7997)
#   INF_DEVICE            cuda|cpu (default: cuda)
#   INF_DTYPE             float16|bfloat16|float32 (default: bfloat16 — A100/H100)
#   INF_BATCH_SIZE        batch (default: 128)
#   INF_EMBED_MAX_LENGTH  token massimi (default: 8192)
#   INF_CUDA_VISIBLE_DEVICES  GPU da usare (default: 0)
set -euo pipefail

QUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1) profilo hardware di questa cartella; 2) override comuni ../servizi.env.
# L'ambiente già impostato vince su entrambi (set -a + default :=).
set -a
[ -f "$QUI/profilo.env" ] && . "$QUI/profilo.env"
[ -f "$QUI/../servizi.env" ] && . "$QUI/../servizi.env"
set +a

VENV="${INF_VENV:-$QUI/infinity_env}"
EMBED_MODEL="${INF_EMBED_MODEL:-BAAI/bge-m3}"
RERANK_MODEL="${INF_RERANK_MODEL:-mixedbread-ai/mxbai-rerank-xsmall-v1}"
HOST="${INF_HOST:-0.0.0.0}"
PORT="${INF_PORT:-7997}"
DEVICE="${INF_DEVICE:-cuda}"
DTYPE="${INF_DTYPE:-bfloat16}"
BATCH_SIZE="${INF_BATCH_SIZE:-128}"
EMBED_MAX_LENGTH="${INF_EMBED_MAX_LENGTH:-8192}"
export CUDA_VISIBLE_DEVICES="${INF_CUDA_VISIBLE_DEVICES:-0}"
[ -n "${HF_HOME:-}" ] && export HF_HOME

PY="$VENV/bin/python"
if [ ! -x "$PY" ]; then
    echo "infinity-serve: manca il venv ($PY). Esegui prima installa-bge-m3-mxbai-rerank.sh." >&2
    exit 1
fi
if [ "$DEVICE" = cuda ] && ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "infinity-serve: nvidia-smi non trovato ma INF_DEVICE=cuda — serve una GPU." >&2
    exit 1
fi

echo "infinity-serve: bge-m3 + mxbai-rerank su http://$HOST:$PORT" \
     "(device=$DEVICE dtype=$DTYPE gpu=$CUDA_VISIBLE_DEVICES batch=$BATCH_SIZE)." \
     "Verifica: curl -s http://127.0.0.1:$PORT/v1/models" >&2

# Infinity v2 serve più modelli ripetendo --model-id; i flag per-modello seguono
# ciascun --model-id.
exec "$PY" -m infinity_emb v2 \
    --host "$HOST" --port "$PORT" \
    --model-id "$EMBED_MODEL" \
      --batch-size "$BATCH_SIZE" \
      --dtype "$DTYPE" \
      --device "$DEVICE" \
    --model-id "$RERANK_MODEL" \
      --batch-size "$BATCH_SIZE" \
      --dtype "$DTYPE" \
      --device "$DEVICE"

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
# mxbai-rerank-xsmall-v1) su CPU, senza GPU. È il comando che l'unità systemd
# lancia (vedi installa-bge-m3-mxbai-rerank-servizi.sh), ma si usa anche a mano, in primo
# piano, per una prova.
#
#   extra/server/infinity-cpu/bge-m3-mxbai-rerank-serve.sh
#
# I default vengono dal profilo.env (device=cpu, float32, batch piccolo). Le
# variabili INF_* dell'ambiente, e un eventuale ../servizi.env, hanno la
# precedenza.
#
#   INF_VENV              venv creato da installa-bge-m3-mxbai-rerank.sh (default: ./infinity_env)
#   INF_EMBED_MODEL       modello embeddings (default: BAAI/bge-m3)
#   INF_RERANK_MODEL      modello reranking (default: mixedbread-ai/mxbai-rerank-xsmall-v1)
#   INF_HOST              host di ascolto (default: 0.0.0.0)
#   INF_PORT              porta (default: 7997)
#   INF_DEVICE            cpu (default: cpu)
#   INF_DTYPE             float32 (default: float32)
#   INF_BATCH_SIZE        batch (default: 8)
#   INF_EMBED_MAX_LENGTH  token massimi (default: 512)
#   OMP_NUM_THREADS       thread CPU (consigliato: numero di core fisici)
set -euo pipefail

QUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

set -a
[ -f "$QUI/profilo.env" ] && . "$QUI/profilo.env"
[ -f "$QUI/../servizi.env" ] && . "$QUI/../servizi.env"
set +a

VENV="${INF_VENV:-$QUI/infinity_env}"
EMBED_MODEL="${INF_EMBED_MODEL:-BAAI/bge-m3}"
RERANK_MODEL="${INF_RERANK_MODEL:-mixedbread-ai/mxbai-rerank-xsmall-v1}"
HOST="${INF_HOST:-0.0.0.0}"
PORT="${INF_PORT:-7997}"
DEVICE="${INF_DEVICE:-cpu}"
DTYPE="${INF_DTYPE:-float32}"
BATCH_SIZE="${INF_BATCH_SIZE:-8}"
EMBED_MAX_LENGTH="${INF_EMBED_MAX_LENGTH:-512}"
[ -n "${HF_HOME:-}" ] && export HF_HOME
[ -n "${OMP_NUM_THREADS:-}" ] && export OMP_NUM_THREADS

PY="$VENV/bin/python"
if [ ! -x "$PY" ]; then
    echo "infinity-serve: manca il venv ($PY). Esegui prima installa-bge-m3-mxbai-rerank.sh." >&2
    exit 1
fi

echo "infinity-serve: bge-m3 + mxbai-rerank su http://$HOST:$PORT" \
     "(device=$DEVICE dtype=$DTYPE batch=$BATCH_SIZE threads=${OMP_NUM_THREADS:-auto})." \
     "Verifica: curl -s http://127.0.0.1:$PORT/v1/models" >&2

# Infinity v2 serve più modelli ripetendo --model-id; i flag per-modello seguono
# ciascun --model-id. Su CPU conviene device cpu e float32.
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

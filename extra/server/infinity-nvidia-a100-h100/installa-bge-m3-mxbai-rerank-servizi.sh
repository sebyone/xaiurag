#!/usr/bin/env bash
# SPDX-License-Identifier: CC0-1.0
# xaiurag — synchronous embedded vector store
# https://github.com/sebyone/xaiurag
#
# Copyright (c) 2026 Sebyone S.r.l. — development team <developers@sebyone.it>
#
# Dedicated to the public domain (CC0 1.0); no warranty. See LICENSE at the
# repository root for the full dedication.

#
# installa-bge-m3-mxbai-rerank-servizi: installa il server Infinity (embeddings bge-m3 +
# reranking mxbai-rerank-xsmall-v1 su A100/H100) come unità systemd, che lancia
# bge-m3-mxbai-rerank-serve.sh. Simmetrico a installa-vlm-servizi.sh di pertineo_agentic.
# Tutto arriva dalla riga di comando.
#
#   sudo extra/server/infinity-nvidia-a100-h100/installa-bge-m3-mxbai-rerank-servizi.sh [opzioni]
#
# L'unità si chiama  xaiurag-[<prefisso>-]infinity.service . Con --prefix più
# installazioni convivono sulla stessa macchina.
#
# Opzioni (ognuna con default; nessuna obbligatoria):
#   -p, --prefix <p>   prefisso del nome dell'unità (default: nessuno).
#   -d, --venv <dir>   venv creato da installa-bge-m3-mxbai-rerank.sh (default: ./infinity_env).
#   -u, --user <ut>    utente/gruppo del servizio (default: $SUDO_USER o utente corrente).
#       --host <ip>    host di ascolto (default: 0.0.0.0)
#       --port <n>     porta (default: 7997)
#       --gpu <n>      GPU (CUDA_VISIBLE_DEVICES) (default: 0)
#       --no-start     abilita l'unità ma non la avvia subito.
#   -n, --dry-run      stampa l'unità senza scrivere niente.
#   -h, --help         questo aiuto.
set -euo pipefail

QUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PREFISSO=""
VENV_DIR="$QUI/infinity_env"
UTENTE="${SUDO_USER:-$(id -un)}"
HOST="0.0.0.0"
PORT="7997"
GPU="0"
AVVIA="si"
DRY_RUN="no"

aiuto() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//; s/^#$//; /^set -euo/d'; }

while [ $# -gt 0 ]; do
    case "$1" in
      -p|--prefix)  PREFISSO="${2:-}"; shift 2 ;;
      -d|--venv)    VENV_DIR="${2:-}"; shift 2 ;;
      -u|--user)    UTENTE="${2:-}"; shift 2 ;;
      --host)       HOST="${2:-}"; shift 2 ;;
      --port)       PORT="${2:-}"; shift 2 ;;
      --gpu)        GPU="${2:-}"; shift 2 ;;
      --no-start)   AVVIA="no"; shift ;;
      -n|--dry-run) DRY_RUN="si"; shift ;;
      -h|--help)    aiuto; exit 0 ;;
      *) echo "$0: opzione sconosciuta: '$1' (--help per l'elenco)" >&2; exit 2 ;;
    esac
done

case "$PREFISSO" in ""|*[A-Za-z0-9_-]) : ;; esac
case "$PREFISSO" in *[!A-Za-z0-9_-]*) echo "$0: prefisso non valido: '$PREFISSO'" >&2; exit 2 ;; esac
case "$PORT" in ''|*[!0-9]*) echo "$0: porta non numerica: '$PORT'" >&2; exit 2 ;; esac
case "$GPU"  in ''|*[!0-9]*) echo "$0: GPU non numerica: '$GPU'" >&2; exit 2 ;; esac

VENV_DIR="$(cd "$VENV_DIR" 2>/dev/null && pwd || true)"
[ -n "$VENV_DIR" ] && [ -x "$VENV_DIR/bin/python" ] \
    || { echo "$0: venv inesistente o incompleto: '$VENV_DIR' (esegui prima installa-bge-m3-mxbai-rerank.sh)." >&2; exit 1; }
SERVE="$QUI/bge-m3-mxbai-rerank-serve.sh"
[ -x "$SERVE" ] || { echo "$0: manca $SERVE (o non è eseguibile)." >&2; exit 1; }

base() { [ -n "$PREFISSO" ] && echo "xaiurag-$PREFISSO-infinity" || echo "xaiurag-infinity"; }
NOME="$(base)"
FILE="/etc/systemd/system/$NOME.service"

contenuto="$(cat <<EOF
# Generato da extra/server/infinity-nvidia-a100-h100/installa-bge-m3-mxbai-rerank-servizi.sh.
# Server Infinity: embeddings bge-m3 + reranking mxbai-rerank-xsmall-v1 (A100/H100)${PREFISSO:+ (prefisso $PREFISSO)}.
[Unit]
Description=xaiurag - server Infinity embeddings+reranking (A100/H100)
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=600
StartLimitBurst=3

[Service]
Type=simple
User=$UTENTE
Group=$UTENTE
WorkingDirectory=$QUI
Environment=PYTHONUNBUFFERED=1
Environment=INF_VENV=$VENV_DIR
Environment=INF_HOST=$HOST
Environment=INF_PORT=$PORT
Environment=INF_CUDA_VISIBLE_DEVICES=$GPU
# Il cold start (download + caricamento su GPU) può durare minuti.
TimeoutStartSec=900
ExecStart=$SERVE
Restart=on-failure
RestartSec=10
SyslogIdentifier=$NOME
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=multi-user.target
EOF
)"

if [ "$DRY_RUN" = si ]; then
    echo "=== $FILE ==="; echo "$contenuto"; echo; echo "(dry-run: niente scritto, niente systemctl)"; exit 0
fi

[ "$(id -u)" -eq 0 ] || { echo "$0: per scrivere in /etc/systemd/system e usare systemctl serve root." >&2; exit 1; }
printf '%s\n' "$contenuto" > "$FILE"; chmod 644 "$FILE"; echo "scritto $FILE"
systemctl daemon-reload
systemctl enable "$NOME.service"
if [ "$AVVIA" = si ]; then
    systemctl restart "$NOME.service"
    systemctl --no-pager --lines=0 status "$NOME.service" | grep -E "^●|Active:" || true
    echo "Verifica (dopo il cold start): curl -s http://127.0.0.1:$PORT/v1/models"
else
    echo "Unità abilitata ma non avviata (--no-start). Avviala con:"
    echo "    sudo systemctl start $NOME.service"
fi

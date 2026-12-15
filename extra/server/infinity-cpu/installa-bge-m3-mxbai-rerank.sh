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
# installa-bge-m3-mxbai-rerank: prepara l'ambiente LOCALE per servire i modelli di
# embeddings (bge-m3) e reranking (mxbai-rerank-xsmall-v1) con Infinity su CPU,
# senza GPU. Crea un virtualenv dedicato, installa torch CPU-only e infinity-emb,
# e verifica i prerequisiti. NON installa il servizio systemd: per quello c'è
# installa-bge-m3-mxbai-rerank-servizi.sh.
#
#   extra/server/infinity-cpu/installa-bge-m3-mxbai-rerank.sh [opzioni]
#
# Opzioni (ognuna ha un default; nessuna è obbligatoria):
#   -d, --venv <dir>     cartella del virtualenv (default: ./infinity_env).
#       --python <path>  interprete Python di base (default: python3; serve 3.9+).
#       --torch <spec>   versione di torch (default: lascia scegliere a pip).
#       --torch-index <url> index dei wheel torch (default: da profilo.env, cpu).
#       --no-verify      salta la verifica dell'import (sconsigliato).
#   -n, --dry-run        stampa i comandi senza eseguirli.
#   -h, --help           questo aiuto.
#
# Prerequisiti DI SISTEMA (una tantum, come root): python3-venv, python3-dev,
# build-essential. Nessun driver GPU né CUDA (è la variante CPU).
set -euo pipefail

QUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$QUI/profilo.env" ] && . "$QUI/profilo.env"

VENV_DIR="$QUI/infinity_env"
PYBASE="python3"
TORCH_VER=""
TORCH_INDEX="${INF_TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"
VERIFICA="si"
DRY_RUN="no"

aiuto() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//; s/^#$//; /^set -euo/d'; }

while [ $# -gt 0 ]; do
    case "$1" in
      -d|--venv)     VENV_DIR="${2:-}"; shift 2 ;;
      --python)      PYBASE="${2:-}"; shift 2 ;;
      --torch)       TORCH_VER="${2:-}"; shift 2 ;;
      --torch-index) TORCH_INDEX="${2:-}"; shift 2 ;;
      --no-verify)   VERIFICA="no"; shift ;;
      -n|--dry-run)  DRY_RUN="si"; shift ;;
      -h|--help)     aiuto; exit 0 ;;
      *) echo "$0: opzione sconosciuta: '$1' (--help per l'elenco)" >&2; exit 2 ;;
    esac
done

esegui() { if [ "$DRY_RUN" = si ]; then printf '    %s\n' "$*"; else "$@"; fi; }
titolo() { echo; echo "== $* =="; }
errore() { echo "installa-bge-m3-mxbai-rerank: $*" >&2; exit 1; }

# -- 1. prerequisiti di sistema (niente GPU) ---------------------------------
titolo "Verifica dei prerequisiti di sistema"
command -v "$PYBASE" >/dev/null 2>&1 || errore "manca $PYBASE. Installa python3-venv/python3-dev."
"$PYBASE" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] >= (3,9) else 1)' \
    || errore "serve Python 3.9+ (trovato $("$PYBASE" -V 2>&1))."
echo "  python: $("$PYBASE" -V 2>&1) ok"
"$PYBASE" -c 'import venv' 2>/dev/null || errore "modulo venv assente: sudo apt install python3-venv."
echo "  venv: ok"
echo "  modalità CPU: nessun driver GPU/CUDA richiesto."

# -- 2. virtualenv ------------------------------------------------------------
titolo "Virtualenv in $VENV_DIR"
if [ -d "$VENV_DIR" ]; then echo "  esiste già: lo riuso (aggiorno i pacchetti)."; else esegui "$PYBASE" -m venv "$VENV_DIR"; fi
PY="$VENV_DIR/bin/python"
[ "$DRY_RUN" = si ] || [ -x "$PY" ] || errore "venv non creato: manca $PY."
titolo "Aggiornamento di pip"; esegui "$PY" -m pip install --upgrade pip

# -- 3. torch CPU-only --------------------------------------------------------
titolo "torch CPU-only (index $TORCH_INDEX)"
if [ -n "$TORCH_VER" ]; then
    esegui "$PY" -m pip install "torch==$TORCH_VER" --index-url "$TORCH_INDEX"
else
    esegui "$PY" -m pip install torch --index-url "$TORCH_INDEX"
fi

# -- 4. infinity-emb ----------------------------------------------------------
titolo "infinity-emb"
esegui "$PY" -m pip install "infinity-emb[all]"
if [ "$VERIFICA" = si ] && [ "$DRY_RUN" != si ]; then
    "$PY" -c "import infinity_emb, torch; print('  infinity-emb ok, torch', torch.__version__, '(CPU)')" \
        || errore "infinity-emb non si importa."
fi

# -- fine ---------------------------------------------------------------------
titolo "Fatto"
cat <<EOF
Ambiente pronto in: $VENV_DIR
  python:  $PY
  avvio:   OMP_NUM_THREADS=<core> $QUI/bge-m3-mxbai-rerank-serve.sh   (porta 7997)
  systemd: sudo $QUI/installa-bge-m3-mxbai-rerank-servizi.sh --venv "$VENV_DIR"

Nota CPU: imposta OMP_NUM_THREADS al numero di core fisici per la migliore resa.
EOF

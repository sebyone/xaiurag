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
# embeddings (bge-m3) e reranking (mxbai-rerank-xsmall-v1) con Infinity su una
# GPU NVIDIA A100 / H100 (datacenter). Crea un virtualenv dedicato, installa
# torch (build cu126, adatta a A100/H100) e infinity-emb, e verifica i
# prerequisiti prima e dopo. NON installa il servizio systemd: per quello c'è
# installa-bge-m3-mxbai-rerank-servizi.sh.
#
#   extra/server/infinity-nvidia-v100/installa-bge-m3-mxbai-rerank.sh [opzioni]
#
# Opzioni (ognuna ha un default; nessuna è obbligatoria):
#   -d, --venv <dir>     cartella del virtualenv (default: ./infinity_env accanto
#                        a questo script).
#       --python <path>  interprete Python di base (default: python3; serve 3.9+).
#       --torch <spec>   versione di torch (default: lascia scegliere a pip).
#       --cuda-index <url> index dei wheel torch (default: da profilo.env, cu126).
#       --gpu <n>        GPU per la VERIFICA CUDA (default: 0).
#       --no-verify      salta la verifica CUDA/torch (sconsigliato).
#   -n, --dry-run        stampa i comandi senza eseguirli.
#   -h, --help           questo aiuto.
#
# Prerequisiti DI SISTEMA (non li installa questo script: servono root, una
# tantum per macchina). Se mancano, lo script lo dice e si ferma:
#   - driver NVIDIA + nvidia-smi funzionante (una A100/H100 visibile)
#   - CUDA 12.x
#   - python3-venv, python3-dev, build-essential
set -euo pipefail

QUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$QUI/profilo.env" ] && . "$QUI/profilo.env"

# -- default ------------------------------------------------------------------
VENV_DIR="$QUI/infinity_env"
PYBASE="python3"
TORCH_VER=""                                   # vuoto = pip risolve
CUDA_INDEX="${INF_TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
GPU="${INF_CUDA_VISIBLE_DEVICES:-0}"
VERIFICA="si"
DRY_RUN="no"
NEEDS_GPU="si"                                 # questa cartella è GPU

aiuto() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//; s/^#$//; /^set -euo/d'; }

while [ $# -gt 0 ]; do
    case "$1" in
      -d|--venv)     VENV_DIR="${2:-}"; shift 2 ;;
      --python)      PYBASE="${2:-}"; shift 2 ;;
      --torch)       TORCH_VER="${2:-}"; shift 2 ;;
      --cuda-index)  CUDA_INDEX="${2:-}"; shift 2 ;;
      --gpu)         GPU="${2:-}"; shift 2 ;;
      --no-verify)   VERIFICA="no"; shift ;;
      -n|--dry-run)  DRY_RUN="si"; shift ;;
      -h|--help)     aiuto; exit 0 ;;
      *) echo "$0: opzione sconosciuta: '$1' (--help per l'elenco)" >&2; exit 2 ;;
    esac
done

esegui() { if [ "$DRY_RUN" = si ]; then printf '    %s\n' "$*"; else "$@"; fi; }
titolo() { echo; echo "== $* =="; }
errore() { echo "installa-bge-m3-mxbai-rerank: $*" >&2; exit 1; }

# -- 1. prerequisiti di sistema ----------------------------------------------
titolo "Verifica dei prerequisiti di sistema"
command -v "$PYBASE" >/dev/null 2>&1 || errore "manca $PYBASE. Installa python3-venv/python3-dev."
"$PYBASE" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] >= (3,9) else 1)' \
    || errore "serve Python 3.9+ (trovato $("$PYBASE" -V 2>&1))."
echo "  python: $("$PYBASE" -V 2>&1) ok"
"$PYBASE" -c 'import venv' 2>/dev/null || errore "modulo venv assente: sudo apt install python3-venv."
echo "  venv: ok"

if [ "$NEEDS_GPU" = si ]; then
    command -v nvidia-smi >/dev/null 2>&1 || errore "nvidia-smi non trovato: serve il driver NVIDIA e una A100/H100."
    echo "  nvidia-smi: $(nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd', ')"
    if ! nvidia-smi --query-gpu=name --format=csv,noheader | grep -qiE "A100|H100"; then
        echo "  ATTENZIONE: nessuna A100/H100 rilevata. Il profilo (dtype bfloat16, batch 128) è tarato"
        echo "              su datacenter; su V100 usa -nvidia-v100, su RTX -nvidia-rtx."
    fi
fi

# -- 2. virtualenv ------------------------------------------------------------
titolo "Virtualenv in $VENV_DIR"
if [ -d "$VENV_DIR" ]; then echo "  esiste già: lo riuso (aggiorno i pacchetti)."; else esegui "$PYBASE" -m venv "$VENV_DIR"; fi
PY="$VENV_DIR/bin/python"
[ "$DRY_RUN" = si ] || [ -x "$PY" ] || errore "venv non creato: manca $PY."
titolo "Aggiornamento di pip"; esegui "$PY" -m pip install --upgrade pip

# -- 3. torch (build cu126 per A100/H100) -----------------------------------------
titolo "torch (index $CUDA_INDEX)"
if [ -n "$TORCH_VER" ]; then
    esegui "$PY" -m pip install "torch==$TORCH_VER" --index-url "$CUDA_INDEX"
else
    esegui "$PY" -m pip install torch --index-url "$CUDA_INDEX"
fi

# -- 4. verifica CUDA/torch ---------------------------------------------------
if [ "$VERIFICA" = si ] && [ "$DRY_RUN" != si ] && [ "$NEEDS_GPU" = si ]; then
    titolo "Verifica CUDA con torch"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" - <<'PYEOF' || errore "prova CUDA fallita: torch non vede la GPU o la build non ha i kernel per questa compute capability."
import torch
assert torch.cuda.is_available(), "torch.cuda.is_available() == False"
cap = torch.cuda.get_device_capability(0)
x = torch.ones(16, 16, device="cuda"); assert float(x.sum()) == 256.0
print(f"  CUDA ok: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}), torch {torch.__version__}")
PYEOF
fi

# -- 5. infinity-emb ----------------------------------------------------------
titolo "infinity-emb"
esegui "$PY" -m pip install "infinity-emb[all]"
if [ "$VERIFICA" = si ] && [ "$DRY_RUN" != si ]; then
    "$PY" -c "import infinity_emb; print('  infinity-emb importato ok')" \
        || errore "infinity-emb non si importa: controlla torch/CUDA."
fi

# -- fine ---------------------------------------------------------------------
titolo "Fatto"
cat <<EOF
Ambiente pronto in: $VENV_DIR
  python:  $PY
  avvio:   $QUI/bge-m3-mxbai-rerank-serve.sh           (porta 7997, entrambi i modelli)
  systemd: sudo $QUI/installa-bge-m3-mxbai-rerank-servizi.sh --venv "$VENV_DIR"
EOF

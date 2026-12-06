#!/usr/bin/env bash
# Client Kaggle avec le jeton propre à ce projet (hors du dépôt), sans toucher à ~/.kaggle.
#   bash scripts/kaggle.sh kernels status abrahila/quant-fr-q0
set -euo pipefail
TOKEN_FILE="${QUANT_FR_KAGGLE_TOKEN:-$HOME/.config/quant-fr/kaggle_token}"
[ -s "$TOKEN_FILE" ] || { echo "Jeton Kaggle absent : $TOKEN_FILE" >&2; exit 1; }
KAGGLE_API_TOKEN="$(cat "$TOKEN_FILE")" exec "$(dirname "$0")/../.venv/bin/kaggle" "$@"

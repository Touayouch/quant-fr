#!/usr/bin/env bash
# Envoie le dernier commit (dataset privé) et lance un script sur Kaggle (2 x T4, privé).
#   bash scripts/kaggle_push.sh quant-fr-q0 scripts/kaggle_q0.sh
# Prérequis : jeton Kaggle dans ~/.config/quant-fr/kaggle_token (jamais dans le dépôt), et data/calib (scripts/prepare_calib.py).
set -euo pipefail
SLUG="$1"; JOB="$2"
cd "$(dirname "$0")/.."
KAGGLE=scripts/kaggle.sh
USER_NAME="$("$KAGGLE" config view | awk -F': ' '/username/ {print $2}')"
EXPECTED="${KAGGLE_ACCOUNT:-abrahila}"
[ "$USER_NAME" = "$EXPECTED" ] || { echo "Compte Kaggle connecté : $USER_NAME (attendu : $EXPECTED)." >&2; exit 1; }
DS="$USER_NAME/quant-fr-code"
CALIB="$USER_NAME/quant-fr-calib"
WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT

[ -z "$(git status --porcelain)" ] || { echo "Modifications non commitées : commit d'abord." >&2; exit 1; }
"$KAGGLE" quota

upload() { # dossier identifiant licence message
  echo "{\"title\": \"${2#*/}\", \"id\": \"$2\", \"licenses\": [{\"name\": \"$3\"}]}" > "$1/dataset-metadata.json"
  if "$KAGGLE" datasets status "$2" >/dev/null 2>&1; then
    "$KAGGLE" datasets version -p "$1" -m "$4" -r zip -q
  else
    "$KAGGLE" datasets create -p "$1" -r zip -q
  fi
  local st=""
  for _ in $(seq 1 30); do
    sleep 10
    st="$("$KAGGLE" datasets status "$2" 2>/dev/null || true)"
    [[ "$st" == *ready* ]] && return 0
  done
  echo "Dataset $2 pas prêt : $st" >&2
  return 1
}

mkdir -p "$WORK/ds" "$WORK/calib" "$WORK/kernel"
git archive --prefix=quant-fr/ HEAD | tar -x -C "$WORK/ds"
upload "$WORK/ds" "$DS" apache-2.0 "commit $(git rev-parse --short HEAD)"
if ! "$KAGGLE" datasets status "$CALIB" >/dev/null 2>&1; then # envoyé une seule fois
  cp -r data/calib/. "$WORK/calib/"
  upload "$WORK/calib" "$CALIB" other "calibration v1"
fi

cat > "$WORK/kernel/run.py" <<PY
import pathlib
import shutil
import subprocess

hits = [p.parent for p in pathlib.Path("/kaggle/input").rglob("pyproject.toml") if (p.parent / "src/quant_fr").exists()]
assert hits, "code introuvable"
shutil.copytree(hits[0], "/tmp/quant-fr")
subprocess.run(["bash", "$JOB"], cwd="/tmp/quant-fr", check=True)
PY
# KERNEL_SOURCES="abrahila/a abrahila/b" : sorties d'autres kernels à monter dans /kaggle/input (modèles finaux).
KSRC=""
for k in ${KERNEL_SOURCES:-}; do KSRC="${KSRC:+$KSRC, }\"$k\""; done
# EXTRA_DATASETS="abrahila/x" : datasets privés de plus (ex. le drafter EAGLE-FR pour Q-E5).
DSRC="\"$DS\", \"$CALIB\""
for d in ${EXTRA_DATASETS:-}; do DSRC="$DSRC, \"$d\""; done
cat > "$WORK/kernel/kernel-metadata.json" <<JSON
{
  "id": "$USER_NAME/$SLUG",
  "title": "$SLUG",
  "code_file": "run.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": [$DSRC],
  "competition_sources": [],
  "kernel_sources": [$KSRC]
}
JSON
"$KAGGLE" kernels push -p "$WORK/kernel" --accelerator NvidiaTeslaT4

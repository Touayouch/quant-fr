#!/usr/bin/env bash
# Envoie le dernier commit (dataset privé) et lance un script sur Kaggle (2 x T4, privé).
#   bash scripts/kaggle_push.sh quant-fr-q0 scripts/kaggle_q0.sh
# Prérequis : jeton Kaggle dans ~/.kaggle (jamais dans le dépôt).
set -euo pipefail
SLUG="$1"; JOB="$2"
cd "$(dirname "$0")/.."
KAGGLE=.venv/bin/kaggle
USER_NAME="$("$KAGGLE" config view | awk -F': ' '/username/ {print $2}')"
DS="$USER_NAME/quant-fr-code"
WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT

[ -z "$(git status --porcelain)" ] || { echo "Modifications non commitées : commit d'abord." >&2; exit 1; }
"$KAGGLE" quota

mkdir -p "$WORK/ds" "$WORK/kernel"
git archive --prefix=quant-fr/ HEAD | tar -x -C "$WORK/ds"
echo "{\"title\": \"quant-fr-code\", \"id\": \"$DS\", \"licenses\": [{\"name\": \"apache-2.0\"}]}" > "$WORK/ds/dataset-metadata.json"
if "$KAGGLE" datasets status "$DS" >/dev/null 2>&1; then
  "$KAGGLE" datasets version -p "$WORK/ds" -m "commit $(git rev-parse --short HEAD)" -r zip -q
else
  "$KAGGLE" datasets create -p "$WORK/ds" -r zip -q
fi
st=""
for _ in $(seq 1 30); do
  sleep 10
  st="$("$KAGGLE" datasets status "$DS" 2>/dev/null || true)"
  [[ "$st" == *ready* ]] && break
done
[[ "$st" == *ready* ]] || { echo "Dataset pas prêt : $st" >&2; exit 1; }

cat > "$WORK/kernel/run.py" <<PY
import pathlib
import shutil
import subprocess

hits = [p.parent for p in pathlib.Path("/kaggle/input").rglob("pyproject.toml") if (p.parent / "src/quant_fr").exists()]
assert hits, "code introuvable"
shutil.copytree(hits[0], "/tmp/quant-fr")
subprocess.run(["bash", "$JOB"], cwd="/tmp/quant-fr", check=True)
PY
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
  "dataset_sources": ["$DS"],
  "competition_sources": [],
  "kernel_sources": ["$USER_NAME/eagle-fr-regen-fr2", "$USER_NAME/eagle-fr-regen-en"]
}
JSON
"$KAGGLE" kernels push -p "$WORK/kernel" --accelerator NvidiaTeslaT4

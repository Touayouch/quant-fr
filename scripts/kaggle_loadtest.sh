#!/usr/bin/env bash
# Test de charge complet du serveur QUANT-FR sur Kaggle (un T4 par modèle) : combien d'utilisateurs par GPU ?
# Deux usages : « chat » (questions courtes, 256 tokens) et « rag » (documents d'environ 2 000 tokens, 128 tokens).
# Qwen3-4B en 16 bits sert de point de comparaison pour le gain du 4 bits.
set -uo pipefail
R=/kaggle/working/results/load
LOG=/kaggle/working/logs
mkdir -p "$R" "$LOG"
export HF_HOME=/tmp/hf UV_HTTP_TIMEOUT=300
pip install -q uv
uv venv -q /tmp/env --python "$(command -v python3)"
uv pip install --python /tmp/env/bin/python vllm==0.34.0 httpx pyarrow > "$LOG/install.txt" 2>&1 \
  || { echo "=> installation : ÉCHEC"; tail -n 20 "$LOG/install.txt"; exit 1; }
export PATH=/tmp/env/bin:$PATH PYTHONPATH=$PWD/src
echo "=> installation finie à ${SECONDS} s"
KEY=$(python3 -c "import secrets; print(secrets.token_hex(16))")
LEVELS="1 2 4 8 16 32 64"

python3 - <<'PY'
import json
from quant_fr import business, evalsets
filler = list(evalsets.news_documents("fr", sentences=10).values())
items = business.long_context(filler, lengths=(2000,), depths=(0.1, 0.5, 0.9), per_cell=22)
with open("/tmp/rag.jsonl", "w", encoding="utf-8") as f:
    for it in items:
        f.write(json.dumps({"prompt": it["prompt"]}, ensure_ascii=False) + "\n")
PY
[ -s /tmp/rag.jsonl ] || { echo "=> questions RAG : ÉCHEC"; exit 1; }
FP16_4B=$(python3 -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-4B'))")

bench() { # gpu port profil nom dossier
  local gpu=$1 port=$2 profile=$3 name=$4 dir=$5 pid
  [ -f "$dir/config.json" ] || { echo "=> $name : modèle introuvable ($dir)"; return 1; }
  CUDA_VISIBLE_DEVICES=$gpu QUANT_FR_PROFILE=$profile QUANT_FR_MODEL_PATH=$dir QUANT_FR_API_KEY=$KEY \
    QUANT_FR_PORT=$port python -m quant_fr.serve > "$LOG/server_$name.txt" 2>&1 &
  pid=$!
  local up=0
  for _ in $(seq 1 120); do curl -sf "http://127.0.0.1:$port/health" > /dev/null && { up=1; break; }; sleep 10; done
  if [ $up = 1 ]; then
    echo "=> $name : prêt à ${SECONDS} s"
    timeout 60m python scripts/load_test.py --url "http://127.0.0.1:$port" --api-key "$KEY" --model "quant-fr-$profile" \
      --concurrency $LEVELS --requests 32 --max-tokens 256 --out "$R/${name}_chat.json" > "$R/${name}_chat.md" 2>&1
    timeout 60m python scripts/load_test.py --url "http://127.0.0.1:$port" --api-key "$KEY" --model "quant-fr-$profile" \
      --concurrency $LEVELS --requests 32 --max-tokens 128 --prompts /tmp/rag.jsonl \
      --out "$R/${name}_rag.json" > "$R/${name}_rag.md" 2>&1
    grep -h "=>" "$R/${name}_chat.md" "$R/${name}_rag.md" | sed "s/^/$name /"
  else
    echo "=> $name : serveur pas prêt"; tail -n 40 "$LOG/server_$name.txt"
  fi
  pkill -P $pid 2>/dev/null; kill $pid 2>/dev/null; sleep 15
}
model() { find /kaggle/input -maxdepth 6 -type d -name "$1" | head -1; }

# Attendre seulement ces deux suites : chaque bench arrête son serveur.
( bench 0 8000 qwen3-4b qwen3_4b_q4 "$(model qwen3_4b_gptq_mix_n512)"
  bench 0 8000 qwen3-4b qwen3_4b_fp16 "$FP16_4B" ) &
c1=$!
( bench 1 8001 qwen3-8b qwen3_8b_q4 "$(model qwen3_8b_gptq_mix_n512)"
  bench 1 8001 ministral-8b ministral_8b_q4 "$(model ministral_8b_gptq_mix_n512)" ) &
c2=$!
wait "$c1" "$c2"
pkill -f "quant_fr.serve|vllm serve" || true
python scripts/capacity.py "$R"/*.json | tee "$R/capacity.md"
echo "=> fini à ${SECONDS} s"

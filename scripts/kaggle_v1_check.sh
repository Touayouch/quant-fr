#!/usr/bin/env bash
# Dernière vérification avant la v1.0, sur Kaggle (2 x T4) : appels d'outils et raisonnement par l'API pour les trois
# modèles, puis Qwen3-4B et Qwen3-8B limités à 7,2 Go, soit 90 % d'un GPU de 8 Go.
set -uo pipefail
R=/kaggle/working/results/v1
LOG=/kaggle/working/logs
mkdir -p "$R" "$LOG"
export HF_HOME=/tmp/hf UV_HTTP_TIMEOUT=300
pip install -q uv
uv venv -q /tmp/env --python "$(command -v python3)"
uv pip install --python /tmp/env/bin/python vllm==0.34.0 httpx > "$LOG/install.txt" 2>&1 \
  || { echo "=> installation : ÉCHEC"; tail -n 20 "$LOG/install.txt"; exit 1; }
export PATH=/tmp/env/bin:$PATH PYTHONPATH=$PWD/src
echo "=> installation finie à ${SECONDS} s"
KEY=$(python3 -c "import secrets; print(secrets.token_hex(16))")

check() { # gpu port profil dossier nom mémoire
  local gpu=$1 port=$2 profile=$3 name=$5 mem=$6 dir pid up=0
  dir=$(find /kaggle/input -maxdepth 6 -type d -name "$4" | head -1)
  [ -n "$dir" ] || { echo "=> $name : modèle introuvable"; return 1; }
  CUDA_VISIBLE_DEVICES=$gpu QUANT_FR_PROFILE=$profile QUANT_FR_MODEL_PATH=$dir QUANT_FR_API_KEY=$KEY \
    QUANT_FR_PORT=$port QUANT_FR_GPU_MEMORY=$mem python -m quant_fr.serve > "$LOG/server_$name.txt" 2>&1 &
  pid=$!
  for _ in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$port/health" > /dev/null && { up=1; break; }
    kill -0 $pid 2>/dev/null || break
    sleep 10
  done
  if [ $up = 1 ]; then
    echo "=> $name : prêt à ${SECONDS} s"
    timeout 20m python scripts/check_api.py --url "http://127.0.0.1:$port" --api-key "$KEY" > "$R/check_$name.txt" 2>&1
    echo "=> $name : check_api code $?"
    timeout 20m python scripts/load_test.py --url "http://127.0.0.1:$port" --api-key "$KEY" --model "quant-fr-$profile" \
      --concurrency 1 8 16 --requests 32 --max-tokens 256 --out "$R/load_$name.json" > "$R/load_$name.md" 2>&1
    nvidia-smi -i $gpu --query-gpu=memory.used,memory.total --format=csv,noheader | tee "$R/memory_$name.txt"
    cat "$R/check_$name.txt"; grep "=>" "$R/load_$name.md"
    grep -hE "GPU KV cache size|Maximum concurrency" "$LOG/server_$name.txt" | cut -c1-220
  else
    echo "=> $name : serveur pas prêt à ${SECONDS} s"; grep -E "Error|error" "$LOG/server_$name.txt" | tail -n 8
  fi
  pkill -P $pid 2>/dev/null; kill $pid 2>/dev/null; sleep 20
}
SMALL=$(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits | awk '{printf "%.3f", 7372 / $1}')
echo "=> part de mémoire pour simuler 8 Go : $SMALL"
( check 0 8000 qwen3-8b qwen3_8b_gptq_mix_n512 qwen3_8b 0.90
  check 0 8000 qwen3-4b qwen3_4b_gptq_mix_n512 qwen3_4b_8go "$SMALL" ) &
c1=$!
( check 1 8001 ministral-8b ministral_8b_gptq_mix_n512 ministral_8b 0.90
  check 1 8001 qwen3-8b qwen3_8b_gptq_mix_n512 qwen3_8b_8go "$SMALL" ) &
c2=$!
wait "$c1" "$c2"
pkill -f "quant_fr.serve|vllm serve" || true
echo "=> fini à ${SECONDS} s"

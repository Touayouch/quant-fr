#!/usr/bin/env bash
# Vérifie le serveur QUANT-FR sur les trois modèles finaux : check_api.py, puis un petit test de charge.
# Qwen3-4B et Qwen3-8B sont aussi essayés avec 7,2 Go, soit 90 % d'un GPU de 8 Go.
set -uo pipefail
source kaggle/env.sh
R=/kaggle/working/results/server
mkdir -p "$R"
install_vllm httpx
KEY=$(openssl rand -hex 16)

check() { # gpu port profil modèle nom mémoire
  local gpu=$1 port=$2 profile=$3 name=$5
  export QUANT_FR_GPU_MEMORY=$6
  if start_server "$gpu" "$port" "$profile" "$(find_model "$4")" "$LOG/server_$name.txt"; then
    echo "=> $name : prêt à ${SECONDS} s"
    "$VLLM_PY" scripts/check_api.py --url "http://127.0.0.1:$port" --api-key "$KEY" | tee "$R/check_$name.txt"
    "$VLLM_PY" scripts/load_test.py --url "http://127.0.0.1:$port" --api-key "$KEY" --model "quant-fr-$profile" \
      --concurrency 1 8 16 --requests 32 --out "$R/load_$name.json" | tee "$R/load_$name.md"
    nvidia-smi -i "$gpu" --query-gpu=memory.used,memory.total --format=csv,noheader | tee "$R/memory_$name.txt"
  else
    echo "=> $name : serveur pas prêt à ${SECONDS} s"
    grep -E "Error|error" "$LOG/server_$name.txt" | tail -n 8
  fi
  stop_server
}
SMALL=$(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits | awk '{printf "%.3f", 7372 / $1}')
{
  check 0 8000 qwen3-8b qwen3_8b_gptq_mix_n512 qwen3_8b 0.90
  check 0 8000 qwen3-4b qwen3_4b_gptq_mix_n512 qwen3_4b_8go "$SMALL"
} &
{
  check 1 8001 ministral-8b ministral_8b_gptq_mix_n512 ministral_8b 0.90
  check 1 8001 qwen3-8b qwen3_8b_gptq_mix_n512 qwen3_8b_8go "$SMALL"
} &
wait
echo "=> fini à ${SECONDS} s"

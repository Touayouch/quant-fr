#!/usr/bin/env bash
# Test de charge du serveur QUANT-FR (un T4 par modèle) : combien d'utilisateurs par GPU ?
# Deux usages : « chat » (questions courtes) et « rag » (documents d'environ 2 000 tokens).
# Qwen3-4B en 16 bits sert de point de comparaison.
set -uo pipefail
source kaggle/env.sh
R=/kaggle/working/results/load
mkdir -p "$R"
install_vllm httpx
KEY=$(openssl rand -hex 16)

"$VLLM_PY" scripts/long_prompts.py --tokens 2000 --n 66 --out /tmp/rag.jsonl || exit 1
FP16_4B=$("$VLLM_PY" -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-4B'))")

load() { # port profil nom options...
  local port=$1 profile=$2 name=$3; shift 3
  timeout 60m "$VLLM_PY" scripts/load_test.py --url "http://127.0.0.1:$port" --api-key "$KEY" --model "quant-fr-$profile" \
    --concurrency 1 2 4 8 16 32 64 --requests 32 --out "$R/$name.json" "$@" > "$R/$name.md" 2> "$LOG/load_$name.txt"
  grep "=>" "$R/$name.md" | sed "s/^/$name /"
}
bench() { # gpu port profil nom dossier
  local gpu=$1 port=$2 profile=$3 name=$4 dir=$5
  if start_server "$gpu" "$port" "$profile" "$dir" "$LOG/server_$name.txt"; then
    echo "=> $name : prêt à ${SECONDS} s"
    load "$port" "$profile" "${name}_chat" --max-tokens 256
    load "$port" "$profile" "${name}_rag" --max-tokens 128 --prompts /tmp/rag.jsonl
  else
    echo "=> $name : serveur pas prêt"
    tail -n 40 "$LOG/server_$name.txt"
  fi
  stop_server
}
{
  bench 0 8000 qwen3-4b qwen3_4b_q4 "$(find_model qwen3_4b_gptq_mix_n512)"
  bench 0 8000 qwen3-4b qwen3_4b_fp16 "$FP16_4B"
} &
{
  bench 1 8001 qwen3-8b qwen3_8b_q4 "$(find_model qwen3_8b_gptq_mix_n512)"
  bench 1 8001 ministral-8b ministral_8b_q4 "$(find_model ministral_8b_gptq_mix_n512)"
} &
wait
"$VLLM_PY" scripts/capacity.py "$R"/*.json | tee "$R/capacity.md"
echo "=> fini à ${SECONDS} s"

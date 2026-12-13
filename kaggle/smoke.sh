#!/usr/bin/env bash
# Essai court de toute la chaîne (environ 20 min) : à lancer après une modification des scripts.
# Petit modèle et peu d'items : on vérifie que tout tourne, les scores ne veulent rien dire.
set -uo pipefail
source kaggle/env.sh
R=/kaggle/working/results/smoke
mkdir -p "$R"
install_vllm sacrebleu httpx
install_llmcompressor
KEY=$(openssl rand -hex 16)
SMALL=Qwen/Qwen3-0.6B
QUANTIZED=/tmp/quant/small
Q4=$(find_model qwen3_4b_gptq_mix_n512)
DRAFTER=$(dirname "$(find /kaggle/input -maxdepth 6 -name model.safetensors -path "*drafter*" | head -1)")
export CUDA_VISIBLE_DEVICES=0

step() { # nom commande...
  local name=$1; shift
  if timeout 20m "$@" > "$LOG/$name.txt" 2>&1; then
    echo "=> $name : OK à ${SECONDS} s"
  else
    echo "=> $name : ÉCHEC à ${SECONDS} s"
    tail -n 25 "$LOG/$name.txt"
  fi
}
step quantize "$QUANT_PY" scripts/quantize.py --model "$SMALL" --method gptq --n 16 --data /kaggle/input --out "$QUANTIZED"
step vllm_check_fp16 "$VLLM_PY" scripts/vllm_check.py --name fp16 --model "$SMALL" --max-new-tokens 32 --out "$R/check"
step vllm_check_gptq "$VLLM_PY" scripts/vllm_check.py --name gptq --model "$QUANTIZED" --max-new-tokens 32 --out "$R/check"
step summarize "$VLLM_PY" scripts/summarize.py "$R/check"
step evaluate_fp16 "$VLLM_PY" scripts/evaluate.py --name fp16 --model "$SMALL" --out "$R/eval" --write-ref --limit 4
step evaluate_gptq "$VLLM_PY" scripts/evaluate.py --name gptq --model "$QUANTIZED" --out "$R/eval" --limit 4
step compare "$VLLM_PY" scripts/compare.py "$R/eval"
step business_fp16 "$VLLM_PY" scripts/business_eval.py --name fp16 --model "$SMALL" --out "$R/business" --limit 4
step business_gptq "$VLLM_PY" scripts/business_eval.py --name gptq --model "$QUANTIZED" --out "$R/business" --limit 4
step business_summary "$VLLM_PY" scripts/business_summary.py "$R/business"
step speed_q4 "$VLLM_PY" scripts/speed.py --name q4 --target "$Q4" --n-per-lang 4 --out "$R/speed"
step speed_q4_e4b "$VLLM_PY" scripts/speed.py --name q4_e4b --target "$Q4" --drafter "$DRAFTER" --n-per-lang 4 --out "$R/speed"
step speed_summary "$VLLM_PY" scripts/speed_summary.py "$R/speed" --base q4
step long_prompts "$VLLM_PY" scripts/long_prompts.py --n 4 --out /tmp/rag.jsonl
if start_server 0 8000 qwen3-4b "$Q4" "$LOG/server.txt"; then
  step check_api "$VLLM_PY" scripts/check_api.py --api-key "$KEY"
  step load_test "$VLLM_PY" scripts/load_test.py --api-key "$KEY" --model quant-fr-qwen3-4b --prompts /tmp/rag.jsonl \
    --concurrency 1 2 --requests 4 --max-tokens 32 --out "$R/load.json"
  step capacity "$VLLM_PY" scripts/capacity.py "$R/load.json"
else
  echo "=> serveur : ÉCHEC"
  tail -n 25 "$LOG/server.txt"
fi
stop_server
echo "=> fini à ${SECONDS} s"

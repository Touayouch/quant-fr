#!/usr/bin/env bash
# Q0, faisabilité sur Kaggle (2 x T4) : noyaux AWQ et GPTQ de vLLM, quantification d'un 4B puis d'un 8B.
# Calibration volontairement minuscule (16 dialogues) : on teste la chaîne, pas la qualité.
# Chaque étape a une durée maximale, et un échec n'arrête pas les suivantes.
set -uo pipefail
OUT=/kaggle/working/results/q0
LOG=/kaggle/working/logs
Q=/tmp/quant
DATA=/kaggle/input
export HF_HOME=/tmp/hf UV_HTTP_TIMEOUT=300
mkdir -p "$OUT" "$LOG" "$Q"
df -h /tmp /kaggle/working; free -g; nvidia-smi -L

pip install -q uv
uv venv -q /tmp/vllm_env --python "$(command -v python3)"
uv pip install --python /tmp/vllm_env/bin/python vllm==0.34.0 > "$LOG/install_vllm.txt" 2>&1 \
  || { echo "=> installation de vLLM : ÉCHEC"; tail -n 20 "$LOG/install_vllm.txt"; exit 1; }
uv venv -q /tmp/quant_env --python "$(command -v python3)"
uv pip install --python /tmp/quant_env/bin/python torch==2.11.0 llmcompressor==0.12.0 > "$LOG/install_quant.txt" 2>&1 \
  || { echo "=> installation de llm-compressor : ÉCHEC"; tail -n 20 "$LOG/install_quant.txt"; }
echo "=> installations finies à ${SECONDS} s"

check() { # nom modèle
  timeout 15m /tmp/vllm_env/bin/python scripts/vllm_check.py --name "$1" --model "$2" --out "$OUT" > "$LOG/vllm_$1.txt" 2>&1
  echo "=> vLLM $1 : code $? à ${SECONDS} s"
}
quantize() { # nom modèle durée_max options...
  local name=$1 model=$2 max=$3; shift 3
  timeout "$max" /tmp/quant_env/bin/python scripts/quantize.py --model "$model" --data "$DATA" --n 16 \
    --out "$Q/$name" "$@" > "$LOG/quant_$name.txt" 2>&1
  local rc=$?
  echo "=> quantification $name : code $rc à ${SECONDS} s"
  [ $rc -eq 0 ] && cp "$Q/$name/quant_info.json" "$OUT/quant_$name.json"
  return $rc
}

(
  export CUDA_VISIBLE_DEVICES=0
  check fp16 Qwen/Qwen3-4B
  check awq_public Qwen/Qwen3-4B-AWQ
  check gptq_public JunHowie/Qwen3-4B-GPTQ-Int4
) &
(
  export CUDA_VISIBLE_DEVICES=1
  quantize gptq_sym Qwen/Qwen3-4B 20m --method gptq && check gptq_sym "$Q/gptq_sym"
  quantize awq_sym Qwen/Qwen3-4B 20m --method awq && check awq_sym "$Q/awq_sym"
  quantize awq_asym Qwen/Qwen3-4B 20m --method awq --scheme W4A16_ASYM && check awq_asym "$Q/awq_asym"
) &
wait

# 8B : la place disque est limitée, on efface d'abord les modèles 4B.
rm -rf "${Q:?}"/* "$HF_HOME"/hub/models--*
export CUDA_VISIBLE_DEVICES=0
if [ "$SECONDS" -lt 6600 ]; then
  quantize 8b_gptq Qwen/Qwen3-8B 35m --method gptq && check 8b_gptq "$Q/8b_gptq"
else
  echo "=> 8B sauté : budget de temps atteint"
fi

python3 scripts/summarize.py "$OUT" --ref fp16 | tee "$OUT/summary.md"
echo "=> fini à ${SECONDS} s"

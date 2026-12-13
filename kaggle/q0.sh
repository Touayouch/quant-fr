#!/usr/bin/env bash
# Q0, faisabilité sur Kaggle (2 x T4) : noyaux AWQ et GPTQ de vLLM, quantification d'un 4B puis d'un 8B.
# Calibration volontairement minuscule (16 dialogues) : on teste la chaîne, pas la qualité.
# Chaque étape a une durée maximale, et un échec n'arrête pas les suivantes.
set -uo pipefail
source kaggle/env.sh
OUT=/kaggle/working/results/q0
Q=/tmp/quant
DATA=/kaggle/input
mkdir -p "$OUT" "$Q"
df -h /tmp /kaggle/working; free -g; nvidia-smi -L

install_vllm
install_llmcompressor

check() { # nom modèle
  timeout 15m "$VLLM_PY" scripts/vllm_check.py --name "$1" --model "$2" --out "$OUT" > "$LOG/vllm_$1.txt" 2>&1
  echo "=> vLLM $1 : code $? à ${SECONDS} s"
}
quantize() { # nom modèle durée_max options...
  local name=$1 model=$2 max=$3; shift 3
  timeout "$max" "$QUANT_PY" scripts/quantize.py --model "$model" --data "$DATA" --n 16 \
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

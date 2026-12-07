#!/usr/bin/env bash
# Q-E1 sur Kaggle (2 x T4) : ce que les versions 4 bits publiques de Qwen3-4B et 8B perdent, en FR et en EN.
# En parallèle du 4B : nouvel essai d'AWQ maison en bf16 (échec en fp16 pendant Q0).
set -uo pipefail
R=/kaggle/working/results
LOG=/kaggle/working/logs
export HF_HOME=/tmp/hf UV_HTTP_TIMEOUT=300
mkdir -p "$R/qe1" "$R/awq_bf16" "$LOG"

pip install -q uv
uv venv -q /tmp/vllm_env --python "$(command -v python3)"
uv pip install --python /tmp/vllm_env/bin/python vllm==0.34.0 sacrebleu pyarrow > "$LOG/install_vllm.txt" 2>&1 \
  || { echo "=> installation de vLLM : ÉCHEC"; tail -n 20 "$LOG/install_vllm.txt"; exit 1; }
uv venv -q /tmp/quant_env --python "$(command -v python3)"
uv pip install --python /tmp/quant_env/bin/python torch==2.11.0 llmcompressor==0.12.0 > "$LOG/install_quant.txt" 2>&1 \
  || echo "=> installation de llm-compressor : ÉCHEC"
echo "=> installations finies à ${SECONDS} s"

evaluate() { # taille nom modèle options...
  local size=$1 name=$2 model=$3; shift 3
  timeout 50m /tmp/vllm_env/bin/python scripts/evaluate.py --name "$name" --model "$model" --out "$R/qe1/$size" "$@" \
    > "$LOG/eval_${size}_$name.txt" 2>&1
  local rc=$?
  grep -h "=>" "$LOG/eval_${size}_$name.txt"
  echo "=> évaluation $size $name : code $rc à ${SECONDS} s"
  return $rc
}

# Essai court : si la chaîne est cassée, on s'arrête avant de consommer du quota.
CUDA_VISIBLE_DEVICES=0 evaluate smoke fp16 Qwen/Qwen3-4B --write-ref --limit 4 \
  || { tail -n 40 "$LOG/eval_smoke_fp16.txt"; exit 1; }
rm -rf "$R/qe1/smoke"

(
  export CUDA_VISIBLE_DEVICES=0
  evaluate 4b fp16 Qwen/Qwen3-4B --write-ref
  evaluate 4b awq_public Qwen/Qwen3-4B-AWQ --revision 74d4bd2bd4bff9cafc9345221320bffb08b406a3
  evaluate 4b gptq_public JunHowie/Qwen3-4B-GPTQ-Int4 --revision 8153b8023d82a50b87b3b5c72e5ac1b63b756ad4
) &
(
  export CUDA_VISIBLE_DEVICES=1
  for scheme in W4A16 W4A16_ASYM; do
    timeout 45m /tmp/quant_env/bin/python scripts/quantize.py --model Qwen/Qwen3-4B --method awq --scheme $scheme --n 16 \
      --data /kaggle/input --out "/tmp/quant/$scheme" > "$LOG/quant_awq_$scheme.txt" 2>&1
    rc=$?
    echo "=> AWQ bf16 $scheme : code $rc à ${SECONDS} s"
    [ $rc -eq 0 ] || continue
    cp "/tmp/quant/$scheme/quant_info.json" "$R/awq_bf16/quant_$scheme.json"
    timeout 15m /tmp/vllm_env/bin/python scripts/vllm_check.py --name "$scheme" --model "/tmp/quant/$scheme" \
      --out "$R/awq_bf16" > "$LOG/vllm_$scheme.txt" 2>&1
    echo "=> vLLM $scheme : code $? à ${SECONDS} s"
  done
) &
wait

export CUDA_VISIBLE_DEVICES=0,1
if evaluate 8b fp16 Qwen/Qwen3-8B --write-ref --tp 2; then
  CUDA_VISIBLE_DEVICES=0 evaluate 8b awq_public Qwen/Qwen3-8B-AWQ --revision 4da05a8edb55c6046cce958586c33b61da07bb79 &
  CUDA_VISIBLE_DEVICES=1 evaluate 8b gptq_public JunHowie/Qwen3-8B-GPTQ-Int4 --revision f08c8ea5f60e1fe34ff4a45edb58e8ca958560c3 &
  wait
fi

for size in 4b 8b; do
  echo "### Qwen3-$size"
  python3 scripts/compare.py "$R/qe1/$size" --ref fp16
done | tee "$R/qe1/summary.md"
echo "=> fini à ${SECONDS} s"

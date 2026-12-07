#!/usr/bin/env bash
# Q-E2 sur Kaggle (2 x T4), partie GPTQ : calibration EN, FR ou mixte sur Qwen3-4B, 128 dialogues, 3 tirages.
set -uo pipefail
R=/kaggle/working/results/qe2
LOG=/kaggle/working/logs
export HF_HOME=/tmp/hf UV_HTTP_TIMEOUT=300
mkdir -p "$R" "$LOG" /tmp/claims

pip install -q uv
uv venv -q /tmp/vllm_env --python "$(command -v python3)"
uv pip install --python /tmp/vllm_env/bin/python vllm==0.34.0 sacrebleu pyarrow > "$LOG/install_vllm.txt" 2>&1 \
  || { echo "=> installation de vLLM : ÉCHEC"; tail -n 20 "$LOG/install_vllm.txt"; exit 1; }
uv venv -q /tmp/quant_env --python "$(command -v python3)"
uv pip install --python /tmp/quant_env/bin/python torch==2.11.0 llmcompressor==0.12.0 > "$LOG/install_quant.txt" 2>&1 \
  || { echo "=> installation de llm-compressor : ÉCHEC"; tail -n 20 "$LOG/install_quant.txt"; exit 1; }
echo "=> installations finies à ${SECONDS} s"

evaluate() { # dossier nom modèle options...
  local dir=$1 name=$2 model=$3; shift 3
  timeout 50m /tmp/vllm_env/bin/python scripts/evaluate.py --name "$name" --model "$model" --out "$dir" "$@" > "$LOG/eval_$name.txt" 2>&1
  local rc=$?
  grep -h "=>" "$LOG/eval_$name.txt"
  echo "=> évaluation $name : code $rc à ${SECONDS} s"
  return $rc
}

# Essai court, puis référence 16 bits complète : sans elle, rien n'est comparable.
export CUDA_VISIBLE_DEVICES=0
evaluate /tmp/smoke smoke Qwen/Qwen3-4B --write-ref --limit 4 || { tail -n 40 "$LOG/eval_smoke.txt"; exit 1; }
evaluate "$R" fp16 Qwen/Qwen3-4B --write-ref || { tail -n 40 "$LOG/eval_fp16.txt"; exit 1; }

worker() {
  export CUDA_VISIBLE_DEVICES=$1
  local seed calib name rc
  for seed in 0 1 2; do
    for calib in en fr mix; do
      name=gptq_${calib}_s$seed
      mkdir "/tmp/claims/$name" 2>/dev/null || continue # déjà pris par l'autre GPU
      [ $SECONDS -lt 21600 ] || { echo "=> $name : non lancé (6 h dépassées)"; continue; }
      timeout 60m /tmp/quant_env/bin/python scripts/quantize.py --model Qwen/Qwen3-4B --method gptq --calib $calib --n 128 \
        --seed $seed --data /kaggle/input --out "/tmp/quant/$name" > "$LOG/quant_$name.txt" 2>&1
      rc=$?
      echo "=> quantification $name : code $rc à ${SECONDS} s"
      if [ $rc -eq 0 ]; then
        mkdir -p "$R/info" && cp "/tmp/quant/$name/quant_info.json" "$R/info/$name.json"
        evaluate "$R" "$name" "/tmp/quant/$name"
      else
        tail -n 15 "$LOG/quant_$name.txt"
      fi
      rm -rf "/tmp/quant/$name"
    done
  done
}
worker 0 &
worker 1 &
wait

{
  echo "### Écart avec le 16 bits, par tirage";           python3 scripts/compare.py "$R" --ref fp16
  echo "### Écart avec le 16 bits, moyenne des tirages";  python3 scripts/compare.py "$R" --ref fp16 --merge-seeds
  echo "### Écart avec la calibration EN, moyenne des tirages"
  python3 scripts/compare.py "$R" --ref gptq_en --merge-seeds --skip fp16
} | tee "$R/summary.md"
echo "=> fini à ${SECONDS} s"

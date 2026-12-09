#!/usr/bin/env bash
# Q-E4, Ministral-3-8B (multimodal, seule la partie texte est quantifiée) : 16 bits, puis GPTQ calibré en EN ou en FR + EN.
set -uo pipefail
MODEL=mistralai/Ministral-3-8B-Instruct-2512-BF16
QUANT_LOCK=1
EVAL_OPTS="--tokenizer-mode hf --text-only"
source scripts/kaggle_lib.sh
setup /kaggle/working/results/qe4_ministral /dev/null
rm -f "$R/ref.json"
ev() { # nom options : 16 bits sur les 2 GPU (16 Go de poids)
  timeout 60m /tmp/vllm_env/bin/python scripts/evaluate.py --model $MODEL --revision fb3313d27dd71163eb24636a1845883489b542f2 \
    --write-ref --tp 2 $EVAL_OPTS --name "$@" > "$LOG/eval_$1.txt" 2>&1 < /dev/null
  local rc=$?; grep -h "=>" "$LOG/eval_$1.txt"; echo "=> évaluation $1 : code $rc à ${SECONDS} s"; return $rc
}
ev smoke --out /tmp/smoke --limit 4 || { tail -n 60 "$LOG/eval_smoke.txt"; exit 1; }
ev fp16 --out "$R" || { tail -n 60 "$LOG/eval_fp16.txt"; exit 1; }
JOBS="gptq_mix_s0 --method gptq --calib mix --n 128 --seed 0
gptq_en_s0 --method gptq --calib en --n 128 --seed 0"
run_jobs 25000

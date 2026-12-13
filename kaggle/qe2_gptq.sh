#!/usr/bin/env bash
# Q-E2, partie GPTQ : calibration EN, FR ou mixte sur Qwen3-4B, 128 dialogues, 3 tirages.
set -uo pipefail
source kaggle/quantize_jobs.sh
setup /kaggle/working/results/qe2

reference() { # dossier options...
  local out=$1; shift
  CUDA_VISIBLE_DEVICES=0 timeout 50m "$VLLM_PY" scripts/evaluate.py --name fp16 --model "$MODEL" --out "$out" --write-ref "$@" \
    > "$LOG/eval_fp16.txt" 2>&1 || { tail -n 40 "$LOG/eval_fp16.txt"; exit 1; }
}
# Essai court, puis référence 16 bits complète : sans elle, rien n'est comparable.
reference /tmp/smoke --limit 4
reference "$R"

JOBS=$(for s in 0 1 2; do for c in en fr mix; do
  echo "gptq_${c}_s$s --method gptq --calib $c --n 128 --seed $s"
done; done)
run_jobs 21600

{
  echo "### Écart avec le 16 bits, par tirage"
  python3 scripts/compare.py "$R" --ref fp16
  echo "### Écart avec le 16 bits, moyenne des tirages"
  python3 scripts/compare.py "$R" --ref fp16 --merge-seeds
  echo "### Écart avec la calibration EN, moyenne des tirages"
  python3 scripts/compare.py "$R" --ref gptq_en --merge-seeds --skip fp16
} | tee "$R/summary.md"

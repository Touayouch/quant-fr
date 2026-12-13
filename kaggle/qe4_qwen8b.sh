#!/usr/bin/env bash
# Q-E4, Qwen3-8B : GPTQ calibré en EN ou en FR + EN, 128 dialogues, 2 tirages. Le 16 bits et sa référence viennent de Q-E1.
set -uo pipefail
MODEL=Qwen/Qwen3-8B
QUANT_LOCK=1
source kaggle/quantize_jobs.sh
setup /kaggle/working/results/qe4_qwen8b results/qe1/ref_8b.json
JOBS=$(for s in 0 1; do for c in mix en; do
  echo "gptq_${c}_s$s --method gptq --calib $c --n 128 --seed $s"
done; done)
run_jobs 21600

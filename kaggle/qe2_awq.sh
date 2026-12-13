#!/usr/bin/env bash
# Q-E2, partie AWQ : calibration EN, FR ou mixte, 128 dialogues, 2 tirages (asymétrique, réglage habituel d'AWQ).
set -uo pipefail
source kaggle/quantize_jobs.sh
setup /kaggle/working/results/qe2_awq
JOBS=$(for s in 0 1; do for c in en fr mix; do
  echo "awq_${c}_s$s --method awq --scheme W4A16_ASYM --calib $c --n 128 --seed $s"
done; done)
run_jobs 25200

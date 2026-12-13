#!/usr/bin/env bash
# Q-E3 : taille (32, 512, 2 048 ; le point 128 vient de Q-E2) et type (Wikipédia) des textes de calibration. GPTQ, FR + EN.
set -uo pipefail
source kaggle/quantize_jobs.sh
setup /kaggle/working/results/qe3
JOBS="gptq_n2048_s0 --method gptq --calib mix --n 2048 --seed 0
$(for s in 0 1 2; do
  echo "gptq_wiki128_s$s --method gptq --calib mix --source wiki --n 128 --seed $s"
  echo "gptq_n512_s$s --method gptq --calib mix --n 512 --seed $s"
  echo "gptq_n32_s$s --method gptq --calib mix --n 32 --seed $s"
done)"
run_jobs 25200

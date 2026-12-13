#!/usr/bin/env bash
# Modèles finaux Qwen3 (4B et 8B) : GPTQ W4A16, 512 dialogues FR + EN (choix de Q-E2 et Q-E3). Les modèles sont gardés.
set -uo pipefail
QUANT_LOCK=1
KEEP=1
source kaggle/quantize_jobs.sh
setup /kaggle/working/results/final
add_ref qwen3_8b results/qe1/ref_8b.json
add_ref qwen3_4b results/qe2/ref.json
JOBS="qwen3_8b/gptq_mix_n512 --model Qwen/Qwen3-8B --method gptq --calib mix --n 512 --seed 0
qwen3_4b/gptq_mix_n512 --model Qwen/Qwen3-4B --method gptq --calib mix --n 512 --seed 0"
run_jobs 30000

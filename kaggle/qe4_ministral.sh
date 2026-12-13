#!/usr/bin/env bash
# Q-E4, Ministral-3-8B (multimodal, seule la partie texte est quantifiée) : GPTQ calibré en EN ou en FR + EN.
# La référence 16 bits a été calculée une fois pour toutes (results/qe4/ref_ministral.json).
set -uo pipefail
MODEL=mistralai/Ministral-3-8B-Instruct-2512-BF16
QUANT_LOCK=1
EVAL_OPTS="--tokenizer-mode hf --text-only"
source kaggle/quantize_jobs.sh
setup /kaggle/working/results/qe4_ministral results/qe4/ref_ministral.json
JOBS="gptq_mix_s0 --method gptq --calib mix --n 128 --seed 0
gptq_en_s0 --method gptq --calib en --n 128 --seed 0"
run_jobs 14400

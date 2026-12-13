#!/usr/bin/env bash
# Modèle final Ministral-3-8B : GPTQ W4A16, 512 dialogues FR + EN, message système par défaut retiré. Le modèle est gardé.
set -uo pipefail
MODEL=mistralai/Ministral-3-8B-Instruct-2512-BF16
QUANT_LOCK=1
KEEP=1
EVAL_OPTS="--tokenizer-mode hf --text-only"
source kaggle/quantize_jobs.sh
setup /kaggle/working/results/final results/qe4/ref_ministral.json
rm -f "$R/ref.json"
add_ref ministral_8b results/qe4/ref_ministral.json
JOBS="ministral_8b/gptq_mix_n512 --method gptq --calib mix --n 512 --seed 0"
run_jobs 9000

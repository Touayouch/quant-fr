#!/usr/bin/env bash
# Q-E4, Ministral-3-8B (multimodal, seule la partie texte est quantifiée) : GPTQ calibré en EN ou en FR + EN.
# v2 : le message système par défaut de Ministral est retiré des textes de calibration (en v1, il remplissait
# les 512 tokens et les deux calibrations étaient identiques). Le 16 bits et sa référence viennent de la v1.
set -uo pipefail
MODEL=mistralai/Ministral-3-8B-Instruct-2512-BF16
QUANT_LOCK=1
EVAL_OPTS="--tokenizer-mode hf --text-only"
source scripts/kaggle_lib.sh
setup /kaggle/working/results/qe4_ministral results/qe4/ref_ministral.json
JOBS="gptq_mix_s0 --method gptq --calib mix --n 128 --seed 0
gptq_en_s0 --method gptq --calib en --n 128 --seed 0"
run_jobs 14400

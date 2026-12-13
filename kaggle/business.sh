#!/usr/bin/env bash
# Tests métier (src/quant_fr/business/) : 16 bits, 4 bits public et QUANT-FR, pour les trois modèles, sur Kaggle (2 x T4).
# Entrées : sorties de quant-fr-final-qwen et quant-fr-final-ministral (modèles QUANT-FR).
set -uo pipefail
source kaggle/env.sh
R=/kaggle/working/results/business
mkdir -p "$R"
install_vllm
MINISTRAL=mistralai/Ministral-3-8B-Instruct-2512-BF16
MISTRAL_OPTS="--tokenizer-mode hf --text-only"

ev() { # gpu(s) sous-dossier nom modèle options...
  local gpus=$1 sub=$2 name=$3 model=$4; shift 4
  [ -n "$model" ] || { echo "=> $sub/$name : modèle introuvable"; return 1; }
  CUDA_VISIBLE_DEVICES=$gpus timeout 60m "$VLLM_PY" scripts/business_eval.py --name "$name" --model "$model" \
    --out "$R/$sub" "$@" > "$LOG/business_${sub}_$name.txt" 2>&1 < /dev/null
  echo "=> $sub/$name : code $? à ${SECONDS} s"
  grep -h "=>" "$LOG/business_${sub}_$name.txt"
  [ -f "$R/$sub/$name.json" ] || tail -n 30 "$LOG/business_${sub}_$name.txt"
}

# Les 16 bits 8B ne tiennent pas sur un T4 : sur les deux GPU, l'un après l'autre.
ev 0,1 qwen3_8b fp16 Qwen/Qwen3-8B --tp 2
ev 0,1 ministral_8b fp16 "$MINISTRAL" --tp 2 --revision fb3313d27dd71163eb24636a1845883489b542f2 $MISTRAL_OPTS
{
  ev 0 qwen3_4b fp16 Qwen/Qwen3-4B
  ev 0 qwen3_4b quant_fr "$(find_model qwen3_4b_gptq_mix_n512)"
  ev 0 qwen3_4b awq_public Qwen/Qwen3-4B-AWQ --revision 74d4bd2bd4bff9cafc9345221320bffb08b406a3
} &
{
  ev 1 qwen3_8b quant_fr "$(find_model qwen3_8b_gptq_mix_n512)"
  ev 1 qwen3_8b awq_public Qwen/Qwen3-8B-AWQ --revision 4da05a8edb55c6046cce958586c33b61da07bb79
  ev 1 ministral_8b quant_fr "$(find_model ministral_8b_gptq_mix_n512)" $MISTRAL_OPTS
} &
wait
for sub in qwen3_4b qwen3_8b ministral_8b; do
  echo "### $sub"
  "$VLLM_PY" scripts/business_summary.py "$R/$sub" --ref fp16
done | tee "$R/summary.md"
echo "=> fini à ${SECONDS} s"

#!/usr/bin/env bash
# Q-E5 : Qwen3-4B 16 bits et QUANT-FR 4 bits, chacun avec et sans le drafter EAGLE-FR (E4b), sur Kaggle (2 x T4).
# Entrées : la sortie de quant-fr-final-qwen (modèle 4 bits) et le dataset privé du drafter.
set -uo pipefail
source kaggle/env.sh
R=/kaggle/working/results/qe5
mkdir -p "$R"
install_vllm

Q4=$(find_model qwen3_4b_gptq_mix_n512)
DRAFTER=$(dirname "$(find /kaggle/input -maxdepth 6 -name model.safetensors -path "*drafter*" | head -1)")
[ -n "$Q4" ] && [ -f "$DRAFTER/config.json" ] || { echo "=> entrées introuvables : modèle « $Q4 », drafter « $DRAFTER »"; exit 1; }
echo "=> modèle 4 bits : $Q4 ; drafter : $DRAFTER"

# Les T4 de Kaggle se brident (limite de puissance) : on relève leur fréquence pour repérer les mesures faussées.
nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.max.sm,temperature.gpu,power.draw,utilization.gpu,clocks_throttle_reasons.active \
  --format=csv,noheader -l 10 > "$LOG/gpu.csv" 2>&1 &
smi=$!

run() { # gpu nom cible [drafter]
  local d=(); [ -n "${4:-}" ] && d=(--drafter "$4")
  mkdir -p "$R/gpu$1"
  CUDA_VISIBLE_DEVICES=$1 timeout 60m "$VLLM_PY" scripts/speed.py --name "$2" --target "$3" "${d[@]}" \
    --out "$R/gpu$1" > "$LOG/speed_gpu$1_$2.txt" 2>&1 < /dev/null
  echo "=> gpu $1, $2 : code $? à ${SECONDS} s"
  grep -h "=>" "$LOG/speed_gpu$1_$2.txt"
}
# Chaque configuration est mesurée deux fois, une par GPU, dans l'ordre inverse.
{
  run 0 fp16 Qwen/Qwen3-4B
  run 0 fp16_e4b Qwen/Qwen3-4B "$DRAFTER"
  run 0 q4 "$Q4"
  run 0 q4_e4b "$Q4" "$DRAFTER"
} &
first=$!
{
  run 1 q4_e4b "$Q4" "$DRAFTER"
  run 1 q4 "$Q4"
  run 1 fp16_e4b Qwen/Qwen3-4B "$DRAFTER"
  run 1 fp16 Qwen/Qwen3-4B
} &
second=$!
wait "$first" "$second"
kill $smi 2>/dev/null
for g in 0 1; do
  echo "### GPU $g"
  "$VLLM_PY" scripts/speed_summary.py "$R/gpu$g" --base fp16
  echo
done | tee "$R/summary.md"
echo "=> fini à ${SECONDS} s"

#!/usr/bin/env bash
# Q-E5 : Qwen3-4B 16 bits et QUANT-FR 4 bits, chacun avec et sans le drafter EAGLE-FR (E4b), sur Kaggle (2 x T4).
# Entrées : la sortie de quant-fr-final-qwen (modèle 4 bits) et le dataset privé du drafter.
set -uo pipefail
R=/kaggle/working/results/qe5
LOG=/kaggle/working/logs
mkdir -p "$R" "$LOG"
export HF_HOME=/tmp/hf UV_HTTP_TIMEOUT=300
pip install -q uv
uv venv -q /tmp/env --python "$(command -v python3)"
uv pip install --python /tmp/env/bin/python vllm==0.34.0 pyarrow > "$LOG/install.txt" 2>&1 \
  || { echo "=> installation : ÉCHEC"; tail -n 20 "$LOG/install.txt"; exit 1; }
echo "=> installation finie à ${SECONDS} s"

Q4=$(find /kaggle/input -maxdepth 6 -type d -name qwen3_4b_gptq_mix_n512 | head -1)
DRAFTER=$(dirname "$(find /kaggle/input -maxdepth 6 -name model.safetensors -path "*drafter*" | head -1)")
[ -n "$Q4" ] && [ -f "$DRAFTER/config.json" ] || { echo "=> entrées introuvables : modèle « $Q4 », drafter « $DRAFTER »"; exit 1; }
echo "=> modèle 4 bits : $Q4 ; drafter : $DRAFTER"

run() { # gpu nom cible [drafter]
  local d=(); [ -n "${4:-}" ] && d=(--drafter "$4")
  CUDA_VISIBLE_DEVICES=$1 timeout 60m /tmp/env/bin/python scripts/speed.py --name "$2" --target "$3" "${d[@]}" \
    --out "$R" > "$LOG/speed_$2.txt" 2>&1 < /dev/null
  echo "=> $2 : code $? à ${SECONDS} s"; grep -h "=>" "$LOG/speed_$2.txt"
}
{ run 0 fp16 Qwen/Qwen3-4B; run 0 fp16_e4b Qwen/Qwen3-4B "$DRAFTER"; } &
{ run 1 q4 "$Q4"; run 1 q4_e4b "$Q4" "$DRAFTER"; } &
wait
/tmp/env/bin/python scripts/speed_summary.py "$R" --base fp16 | tee "$R/summary.md"
echo "=> fini à ${SECONDS} s"

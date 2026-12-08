# Fonctions communes aux calculs Kaggle (2 x T4), Qwen3-4B par défaut. À charger avec « source ».
# Réponses 16 bits de référence figées (4B : results/qe2/ref.json) : toutes les expériences sont comparables.
# QUANT_LOCK=1 : une seule quantification à la fois (deux modèles 8B ne tiennent pas ensemble en RAM).
MODEL=${MODEL:-Qwen/Qwen3-4B}
LOG=/kaggle/working/logs
export HF_HOME=/tmp/hf UV_HTTP_TIMEOUT=300
mkdir -p "$LOG" /tmp/claims

setup() { # dossier de résultats, fichier de référence
  R=$1
  mkdir -p "$R/info"
  cp "${2:-results/qe2/ref.json}" "$R/ref.json"
  pip install -q uv
  uv venv -q /tmp/vllm_env --python "$(command -v python3)"
  uv pip install --python /tmp/vllm_env/bin/python vllm==0.34.0 sacrebleu pyarrow > "$LOG/install_vllm.txt" 2>&1 \
    || { echo "=> installation de vLLM : ÉCHEC"; tail -n 20 "$LOG/install_vllm.txt"; exit 1; }
  uv venv -q /tmp/quant_env --python "$(command -v python3)"
  uv pip install --python /tmp/quant_env/bin/python torch==2.11.0 llmcompressor==0.12.0 > "$LOG/install_quant.txt" 2>&1 \
    || { echo "=> installation de llm-compressor : ÉCHEC"; tail -n 20 "$LOG/install_quant.txt"; exit 1; }
  echo "=> installations finies à ${SECONDS} s"
}

worker() { # gpu secondes ; lit JOBS : une ligne « nom options de quantize.py » par modèle
  export CUDA_VISIBLE_DEVICES=$1
  local limit=$2 name opts rc lock=()
  [ -z "${QUANT_LOCK:-}" ] || lock=(flock /tmp/quant.lock)
  while read -r name opts; do
    [ -n "$name" ] || continue
    mkdir "/tmp/claims/$name" 2>/dev/null || continue # déjà pris par l'autre GPU
    [ $SECONDS -lt "$limit" ] || { echo "=> $name : non lancé (limite de temps)"; continue; }
    # shellcheck disable=SC2086
    "${lock[@]}" timeout 240m /tmp/quant_env/bin/python scripts/quantize.py --model "$MODEL" $opts --data /kaggle/input \
      --out "/tmp/quant/$name" > "$LOG/quant_$name.txt" 2>&1 < /dev/null
    rc=$?
    echo "=> quantification $name : code $rc à ${SECONDS} s"
    if [ $rc -eq 0 ]; then
      cp "/tmp/quant/$name/quant_info.json" "$R/info/$name.json"
      timeout 50m /tmp/vllm_env/bin/python scripts/evaluate.py --name "$name" --model "/tmp/quant/$name" --out "$R" \
        > "$LOG/eval_$name.txt" 2>&1 < /dev/null
      rc=$?
      grep -h "=>" "$LOG/eval_$name.txt"
      echo "=> évaluation $name : code $rc à ${SECONDS} s"
    else
      tail -c 2000 "$LOG/quant_$name.txt"
    fi
    rm -rf "/tmp/quant/$name"
  done <<< "$JOBS"
}

run_jobs() { # secondes après lesquelles on ne lance plus rien
  worker 0 "$1" &
  worker 1 "$1" &
  wait
  echo "=> fini à ${SECONDS} s"
}

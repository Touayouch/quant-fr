# Environnement commun des calculs Kaggle (2 x T4). À charger avec « source », depuis la racine du dépôt.
# vLLM et llm-compressor demandent des versions de torch différentes : chacun a son environnement.
LOG=/kaggle/working/logs
VLLM_PY=/tmp/vllm_env/bin/python
QUANT_PY=/tmp/quant_env/bin/python
export HF_HOME=/tmp/hf UV_HTTP_TIMEOUT=300 PYTHONPATH="$PWD/src"
mkdir -p "$LOG"

make_env() { # nom paquets...
  local name=$1; shift
  pip install -q uv
  uv venv -q "/tmp/$name" --python "$(command -v python3)"
  if ! uv pip install --python "/tmp/$name/bin/python" "$@" > "$LOG/install_$name.txt" 2>&1; then
    echo "=> installation de $name : ÉCHEC"
    tail -n 20 "$LOG/install_$name.txt"
    exit 1
  fi
  echo "=> $name installé à ${SECONDS} s"
}
install_vllm() {
  make_env vllm_env vllm==0.34.0 pyarrow "$@"
  export PATH="/tmp/vllm_env/bin:$PATH" # quant_fr.serve appelle la commande « vllm »
}
install_llmcompressor() { make_env quant_env torch==2.11.0 llmcompressor==0.12.0; }

# Dossier d'un modèle monté depuis la sortie d'un autre kernel.
find_model() { find /kaggle/input -maxdepth 6 -type d -name "$1" | head -1; }

# Lance le serveur QUANT-FR sur un GPU et attend qu'il réponde. Variables lues : KEY, et QUANT_FR_* si besoin.
start_server() { # gpu port profil dossier journal
  CUDA_VISIBLE_DEVICES=$1 QUANT_FR_PORT=$2 QUANT_FR_PROFILE=$3 QUANT_FR_MODEL_PATH=$4 QUANT_FR_API_KEY=$KEY \
    "$VLLM_PY" -m quant_fr.serve > "$5" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$2/health" > /dev/null && return 0
    kill -0 "$SERVER_PID" 2> /dev/null || return 1
    sleep 10
  done
  return 1
}
stop_server() {
  pkill -P "$SERVER_PID" 2> /dev/null
  kill "$SERVER_PID" 2> /dev/null
  sleep 15 # le temps que la mémoire du GPU soit rendue
}

#!/usr/bin/env bash
# Vérifie le serveur QUANT-FR (python -m quant_fr.serve, sans Docker) sur les modèles finaux, sur Kaggle (2 x T4) :
# Qwen3-8B sur le GPU 0 et Ministral-8B sur le GPU 1, puis check_api.py et un petit test de charge.
set -uo pipefail
R=/kaggle/working/results/product
LOG=/kaggle/working/logs
mkdir -p "$R" "$LOG"
export HF_HOME=/tmp/hf UV_HTTP_TIMEOUT=300
pip install -q uv
uv venv -q /tmp/env --python "$(command -v python3)"
uv pip install --python /tmp/env/bin/python vllm==0.34.0 httpx > "$LOG/install.txt" 2>&1 \
  || { echo "=> installation : ÉCHEC"; tail -n 20 "$LOG/install.txt"; exit 1; }
export PATH=/tmp/env/bin:$PATH PYTHONPATH=$PWD/src
echo "=> installation finie à ${SECONDS} s"
KEY=$(python3 -c "import secrets; print(secrets.token_hex(16))")

start() { # profil gpu port dossier
  local dir; dir=$(find /kaggle/input -maxdepth 5 -type d -name "$4" | head -1)
  [ -n "$dir" ] || { echo "=> $1 : modèle $4 introuvable"; return 1; }
  CUDA_VISIBLE_DEVICES=$2 QUANT_FR_PROFILE=$1 QUANT_FR_MODEL_PATH=$dir QUANT_FR_API_KEY=$KEY QUANT_FR_PORT=$3 \
    QUANT_FR_MAX_MODEL_LEN=8192 nohup python -m quant_fr.serve > "$LOG/server_$1.txt" 2>&1 &
}
ready() { # port
  for _ in $(seq 1 120); do curl -sf "http://127.0.0.1:$1/health" > /dev/null && return 0; sleep 10; done; return 1
}
check() { # profil port niveaux...
  local p=$1 port=$2; shift 2
  if ! ready "$port"; then echo "=> $p : serveur pas prêt"; tail -n 40 "$LOG/server_$p.txt"; return 1; fi
  echo "=> $p : prêt à ${SECONDS} s"
  python scripts/check_api.py --url "http://127.0.0.1:$port" --api-key "$KEY" | tee "$R/check_$p.txt"
  python scripts/load_test.py --url "http://127.0.0.1:$port" --api-key "$KEY" --model "quant-fr-$p" \
    --concurrency "$@" --requests 48 --max-tokens 256 --out "$R/load_$p.json" | tee "$R/load_$p.md"
  if grep -q "Durand" "$LOG/server_$p.txt"; then echo "=> $p : le contenu des requêtes apparaît dans les journaux"; else echo "=> $p : aucun contenu de requête dans les journaux"; fi
}
start qwen3-8b 0 8000 qwen3_8b_gptq_mix_n512
start ministral-8b 1 8001 ministral_8b_gptq_mix_n512
# Attendre seulement les vérifications : un simple « wait » attendrait aussi les serveurs, qui ne s'arrêtent jamais.
timeout 75m bash -c "$(declare -f ready check); KEY=$KEY R=$R LOG=$LOG; check qwen3-8b 8000 1 8 32" &
c1=$!
timeout 75m bash -c "$(declare -f ready check); KEY=$KEY R=$R LOG=$LOG; check ministral-8b 8001 1 8 32" &
c2=$!
wait "$c1" "$c2"
pkill -f "quant_fr.serve|vllm serve" || true
grep -h "quant-fr :" "$LOG"/server_*.txt
echo "=> fini à ${SECONDS} s"

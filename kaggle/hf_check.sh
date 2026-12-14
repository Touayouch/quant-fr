#!/usr/bin/env bash
# Télécharge les trois modèles publiés sur Hugging Face, sans compte, puis vérifie le serveur avec chacun.
set -uo pipefail
source kaggle/env.sh
R=/kaggle/working/results/hf
mkdir -p "$R"
install_vllm httpx
KEY=$(openssl rand -hex 16)

check() { # gpu port profil dépôt
  local dir=/tmp/models/$3 name=$3
  if ! hf download "Hassan-touayouch/$4" --local-dir "$dir" > "$LOG/download_$name.txt" 2>&1; then
    echo "=> $name : téléchargement ÉCHEC"
    tail -n 10 "$LOG/download_$name.txt"
    return
  fi
  echo "=> $name : téléchargé à ${SECONDS} s"
  if start_server "$1" "$2" "$3" "$dir" "$LOG/server_$name.txt"; then
    echo "=> $name : prêt à ${SECONDS} s"
    "$VLLM_PY" scripts/check_api.py --url "http://127.0.0.1:$2" --api-key "$KEY" 2>&1 | tee "$R/check_$name.txt"
  else
    echo "=> $name : serveur pas prêt à ${SECONDS} s"
    grep -E "Error|error" "$LOG/server_$name.txt" | tail -n 8
  fi
  stop_server
}
{
  check 0 8000 qwen3-4b QUANT-FR-Qwen3-4B
  check 0 8000 qwen3-8b QUANT-FR-Qwen3-8B
} &
check 1 8001 ministral-8b QUANT-FR-Ministral-3-8B &
wait
echo "=> fini à ${SECONDS} s"

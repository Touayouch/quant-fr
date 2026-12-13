"""Lance le serveur vLLM (API compatible OpenAI) avec les réglages QUANT-FR d'un modèle.

    QUANT_FR_PROFILE=qwen3-8b QUANT_FR_API_KEY=... python -m quant_fr.serve
    python -m quant_fr.serve --dry-run        # affiche la commande sans rien lancer

Variables d'environnement :
    QUANT_FR_PROFILE        qwen3-4b, qwen3-8b ou ministral-8b (obligatoire)
    QUANT_FR_MODEL_DIR      dossier qui contient les modèles (défaut : /models)
    QUANT_FR_MODEL_PATH     chemin complet du modèle, si son dossier n'a pas le nom attendu
    QUANT_FR_API_KEY        clé demandée aux clients (obligatoire, sauf QUANT_FR_ALLOW_NO_API_KEY=1)
    QUANT_FR_MAX_MODEL_LEN  contexte maximum en tokens (défaut : 8192)
    QUANT_FR_GPU_MEMORY     part de la mémoire GPU réservée par vLLM (défaut : 0.90)
    QUANT_FR_TP             nombre de GPU (défaut : 1)
    QUANT_FR_THINKING       1 pour laisser Qwen3 « réfléchir » avant de répondre (défaut : 0)
    QUANT_FR_PORT           port HTTP (défaut : 8000)
    QUANT_FR_EXTRA_ARGS     options vLLM en plus, telles quelles
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    base_model: str  # modèle 16 bits d'origine (licence, documentation)
    directory: str  # nom du dossier du modèle quantifié
    vllm_args: tuple[str, ...] = field(default_factory=tuple)
    thinking_key: str | None = None  # option du modèle de chat qui active le raisonnement


# Appels d'outils (champ « tools » de l'API) : le format dépend du modèle.
TOOLS = ("--enable-auto-tool-choice", "--tool-call-parser")

PROFILES: dict[str, Profile] = {
    "qwen3-4b": Profile(
        "Qwen/Qwen3-4B", "qwen3_4b_gptq_mix_n512", ("--reasoning-parser", "qwen3", *TOOLS, "hermes"), "enable_thinking"
    ),
    "qwen3-8b": Profile(
        "Qwen/Qwen3-8B", "qwen3_8b_gptq_mix_n512", ("--reasoning-parser", "qwen3", *TOOLS, "hermes"), "enable_thinking"
    ),
    # Ministral 3 est multimodal : seule la partie texte est servie, avec son modèle de chat Jinja.
    "ministral-8b": Profile(
        "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "ministral_8b_gptq_mix_n512",
        ("--tokenizer-mode", "hf", "--limit-mm-per-prompt", '{"image": 0}', *TOOLS, "mistral"),
    ),
}


class ConfigError(ValueError):
    pass


def _flag(env: dict[str, str], name: str) -> bool:
    return env.get(name, "0").strip().lower() in ("1", "true", "yes", "oui")


def build_command(env: dict[str, str], check_files: bool = True) -> list[str]:
    name = env.get("QUANT_FR_PROFILE", "").strip()
    if name not in PROFILES:
        raise ConfigError(f"QUANT_FR_PROFILE doit valoir {', '.join(PROFILES)} (reçu : {name or 'rien'})")
    profile = PROFILES[name]

    model = Path(env.get("QUANT_FR_MODEL_PATH") or Path(env.get("QUANT_FR_MODEL_DIR", "/models")) / profile.directory)
    if check_files and not (model / "config.json").is_file():
        raise ConfigError(f"modèle introuvable : {model}/config.json")

    key = env.get("QUANT_FR_API_KEY", "").strip()
    if not key and not _flag(env, "QUANT_FR_ALLOW_NO_API_KEY"):
        raise ConfigError(
            "QUANT_FR_API_KEY est vide : définissez une clé, ou QUANT_FR_ALLOW_NO_API_KEY=1 pour un essai local"
        )

    try:
        memory = float(env.get("QUANT_FR_GPU_MEMORY", "0.90"))
        max_len = int(env.get("QUANT_FR_MAX_MODEL_LEN", "8192"))
        tp = int(env.get("QUANT_FR_TP", "1"))
        port = int(env.get("QUANT_FR_PORT", "8000"))
    except ValueError as e:
        raise ConfigError(f"valeur numérique invalide : {e}") from None
    if not 0.1 <= memory <= 0.98 or max_len < 512 or tp < 1:
        raise ConfigError(
            "QUANT_FR_GPU_MEMORY doit être entre 0.1 et 0.98, QUANT_FR_MAX_MODEL_LEN >= 512, QUANT_FR_TP >= 1"
        )

    cmd = [
        "vllm",
        "serve",
        str(model),
        "--served-model-name",
        f"quant-fr-{name}",
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        # fp16 : les poids 4 bits de vLLM ne marchent pas en bf16 sur les T4 (sm75), et fp16 marche partout.
        "--dtype",
        "float16",
        "--max-model-len",
        str(max_len),
        "--gpu-memory-utilization",
        str(memory),
        "--tensor-parallel-size",
        str(tp),
        *profile.vllm_args,
    ]
    if profile.thinking_key:
        cmd += ["--default-chat-template-kwargs", json.dumps({profile.thinking_key: _flag(env, "QUANT_FR_THINKING")})]
    return cmd + shlex.split(env.get("QUANT_FR_EXTRA_ARGS", ""))


def server_env(env: dict[str, str]) -> dict[str, str]:
    """Environnement de vLLM : la clé passe par VLLM_API_KEY, jamais par la ligne de commande (visible dans ps)."""
    out = dict(env)
    key = env.get("QUANT_FR_API_KEY", "").strip()
    if key:
        out["VLLM_API_KEY"] = key
    else:
        out.pop("VLLM_API_KEY", None)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="affiche la commande vLLM sans la lancer")
    args = ap.parse_args(argv)
    env = dict(os.environ)
    try:
        cmd = build_command(env, check_files=not args.dry_run)
    except ConfigError as e:
        sys.exit(f"quant-fr : {e}")
    print("quant-fr :", shlex.join(cmd), flush=True)
    if not args.dry_run:
        os.execvpe(cmd[0], cmd, server_env(env))


if __name__ == "__main__":
    main()

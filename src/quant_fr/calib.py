"""Textes de calibration : réponses régénérées par Qwen3-4B dans EAGLE-FR (shards JSONL)."""

from __future__ import annotations

import json
import random
from pathlib import Path

SHARD_DIRS = {"fr": "qwen3_4b_fr_all", "en": "qwen3_4b_en"}


def load_dialogues(root: str | Path, lang: str) -> list[dict]:
    """Dialogues complets (non tronqués), sans doublon, triés par id."""
    shards = sorted(Path(root).rglob(f"{SHARD_DIRS[lang]}/shard_*.jsonl"))
    if not shards:
        raise FileNotFoundError(f"aucun shard {SHARD_DIRS[lang]} sous {root}")
    rows = {}
    for shard in shards:
        with shard.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["lang"] == lang and r["finish_reason"] == "stop" and r["response"].strip():
                    rows[r["id"]] = {"id": r["id"], "lang": lang, "prompt": r["prompt"], "response": r["response"]}
    return [rows[k] for k in sorted(rows)]


def select(root: str | Path, kind: str, n: int, seed: int = 0) -> list[dict]:
    """n dialogues pour kind = fr, en ou mix (moitié FR, moitié EN). Même seed : un petit n est inclus dans un grand."""
    langs = ["fr", "en"] if kind == "mix" else [kind]
    if n % len(langs):
        raise ValueError("n doit être pair pour un mélange")
    per_lang = n // len(langs)
    picked = []
    for lang in langs:
        rows = load_dialogues(root, lang)
        random.Random(seed).shuffle(rows)
        if len(rows) < per_lang:
            raise ValueError(f"{len(rows)} dialogues {lang}, {per_lang} demandés")
        picked.append(rows[:per_lang])
    return [r for group in zip(*picked) for r in group]

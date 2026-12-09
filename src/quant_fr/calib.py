"""Textes de calibration : réponses régénérées par Qwen3-4B dans EAGLE-FR (shards JSONL)."""

from __future__ import annotations

import json
import random
from pathlib import Path

WIKI_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
WIKI_SHARDS = {"fr": 17, "en": 41}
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


def wikipedia(kind: str, n: int, seed: int = 0) -> list[str]:
    """n débuts d'articles Wikipédia (2 000 caractères au moins), pour comparer aux dialogues."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    langs = ["fr", "en"] if kind == "mix" else [kind]
    if n % len(langs):
        raise ValueError("n doit être pair pour un mélange")
    picked = []
    for lang in langs:
        rng = random.Random(f"{seed}-{lang}")
        shard = f"20231101.{lang}/train-{rng.randrange(WIKI_SHARDS[lang]):05d}-of-{WIKI_SHARDS[lang]:05d}.parquet"
        path = hf_hub_download("wikimedia/wikipedia", shard, repo_type="dataset", revision=WIKI_REVISION)
        texts = pq.ParquetFile(path).read(columns=["text"])["text"]
        rows = []
        for i in rng.sample(range(len(texts)), len(texts)):
            if len(rows) == n // len(langs):
                break
            text = texts[i].as_py()
            if len(text) >= 2000:
                rows.append(text)
        if len(rows) < n // len(langs):
            raise ValueError(f"pas assez d'articles dans {shard}")
        picked.append(rows)
    return [t for group in zip(*picked) for t in group]


def drop_shared_prefix(rows: list[list[int]], keep: int = 1, min_len: int = 64) -> list[list[int]]:
    """Retire le début commun à tous les exemples s'il dépasse min_len tokens, en gardant ses `keep` premiers.

    Certains modèles de chat (Ministral 3) ajoutent un long message système par défaut : sans cela,
    la calibration tronquée ne verrait que ce message, le même pour tous les exemples.
    """
    if len(rows) < 2:
        return rows
    n = 0
    for column in zip(*rows):
        if any(t != column[0] for t in column):
            break
        n += 1
    return rows if n <= min_len else [r[:keep] + r[n:] for r in rows]

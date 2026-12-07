"""Comparaisons appariées, avec intervalles de confiance à 95 % par bootstrap sur les items."""

from __future__ import annotations

import random
import re


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def paired_deltas(ref: dict[str, float], hyp: dict[str, float]) -> dict[str, float]:
    if not ref or ref.keys() != hyp.keys():
        raise ValueError("comparaison appariée : il faut les mêmes items")
    return {k: hyp[k] - ref[k] for k in ref}


def bootstrap(values: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(moyenne, borne basse, borne haute)."""
    rng = random.Random(seed)
    means = sorted(_mean(rng.choices(values, k=len(values))) for _ in range(n_boot))
    return _mean(values), means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def merge_seeds(runs: dict[str, dict]) -> dict[str, dict]:
    """Moyenne par item des tirages nom_s0, nom_s1... ; seules les mesures présentes dans tous les tirages sont gardées."""
    groups: dict[str, list[dict]] = {}
    for name, scores in runs.items():
        groups.setdefault(re.sub(r"_s\d+$", "", name), []).append(scores)
    out: dict[str, dict] = {}
    for name, group in groups.items():
        out[name] = {}
        for metric, by_lang in group[0].items():
            langs = [x for x in by_lang if all(x in g.get(metric, {}) for g in group)]
            if langs:
                out[name][metric] = {x: {k: _mean([g[metric][x][k] for g in group]) for k in by_lang[x]} for x in langs}
    return out

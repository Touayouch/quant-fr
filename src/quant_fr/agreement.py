"""Accord en greedy entre un modèle quantifié et sa version 16 bits, token par token."""

from __future__ import annotations


def common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def agreement(ref: dict[str, list[int]], hyp: dict[str, list[int]]) -> dict:
    """Taux de réponses identiques, et part moyenne de la réponse de référence reproduite avant la 1re différence."""
    if not ref or ref.keys() != hyp.keys():
        raise ValueError("les deux modèles doivent avoir répondu aux mêmes prompts")
    same = [ref[k] == hyp[k] for k in ref]
    prefix = [common_prefix(ref[k], hyp[k]) / max(len(ref[k]), 1) for k in ref]
    return {"n": len(ref), "identical": sum(same) / len(same), "prefix": sum(prefix) / len(prefix)}

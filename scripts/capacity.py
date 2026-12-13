"""Capacité d'un GPU : nombre d'utilisateurs simultanés servis correctement, d'après les fichiers de load_test.py.

    python scripts/capacity.py results/load/*.json
Servi correctement : aucune erreur, 1er token en moins de --ttft secondes (p95) et au moins --speed tokens/s
pour 90 % des utilisateurs (environ 3 fois la vitesse de lecture).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def capacity(levels: list[dict], ttft: float, speed: float) -> int:
    best = 0
    for lv in sorted(levels, key=lambda x: x["concurrency"]):
        ok = (
            lv["errors"] == 0
            and lv.get("ttft_p95") is not None
            and lv["ttft_p95"] <= ttft
            and (lv.get("user_tok_s_p10") or 0) >= speed
        )
        if not ok:
            break
        best = lv["concurrency"]
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ttft", type=float, default=2.0)
    ap.add_argument("--speed", type=float, default=10.0)
    args = ap.parse_args()
    print(
        f"| Configuration | Utilisateurs servis (1er token p95 ≤ {args.ttft:g} s, ≥ {args.speed:g} tokens/s) "
        "| Débit max (tokens/s) |\n|---|---|---|"
    )
    for f in args.files:
        data = json.loads(Path(f).read_text(encoding="utf-8"))
        peak = max(lv["output_tokens_per_s"] for lv in data["levels"])
        print(f"| {Path(f).stem} | {capacity(data['levels'], args.ttft, args.speed)} | {peak:.0f} |")


if __name__ == "__main__":
    main()

"""Tableau Q-E5 : tokens/s, gain face au 16 bits seul, τ, et sortie identique avec et sans drafter.

    python scripts/speed_summary.py results/qe5 --base fp16
Le drafter d'une configuration « X_e4b » est comparé à « X » (même cible) pour le contrôle sans perte.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def same_share(a: dict, b: dict) -> float | None:
    keys = a.keys() & b.keys()
    return sum(a[k] == b[k] for k in keys) / len(keys) if keys else None


def summary(runs: dict[str, dict], base: str) -> str:
    keys = sorted({k for r in runs.values() for k in r.get("runs", {})},
                  key=lambda k: (k.split("_b")[0] != "fr", int(k.split("_b")[1])))
    head = " | ".join(f"{k.replace('_b', ' batch ')}" for k in keys)
    lines = [f"| Configuration | {head} | τ FR (batch 1) | Sortie identique sans drafter |",
             "|---" * (len(keys) + 3) + "|"]
    ref = runs.get(base, {}).get("runs", {})
    for name, r in runs.items():
        if "load_error" in r:
            lines.append(f"| {name} | " + " | ".join("échec" for _ in keys) + " | | |")
            continue
        cells = []
        for k in keys:
            run = r["runs"].get(k)
            if not run:
                cells.append("")
                continue
            gain = f" (×{run['tok_per_s'] / ref[k]['tok_per_s']:.2f})" if k in ref and name != base else ""
            cells.append(f"{run['tok_per_s']:.1f}{gain}")
        tau = r["runs"].get("fr_b1", {}).get("tau")
        plain = runs.get(name.rsplit("_", 1)[0]) if r.get("drafter") else None
        same = None
        if plain and "fr_b1" in plain.get("runs", {}):
            shares = [same_share(r["runs"][f"{lang}_b1"]["texts"], plain["runs"][f"{lang}_b1"]["texts"])
                      for lang in ("fr", "en") if f"{lang}_b1" in r["runs"] and f"{lang}_b1" in plain["runs"]]
            shares = [s for s in shares if s is not None]
            same = sum(shares) / len(shares) if shares else None
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {tau if tau else ''} | "
                     + (f"{same:.0%}" if same is not None else "") + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--base", default="fp16")
    args = ap.parse_args()
    runs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(args.dir).glob("*.json"))}
    print(summary(runs, args.base))


if __name__ == "__main__":
    main()

"""Tableau des sorties de speed.py : tokens/s, gain face à une base, τ, et sorties identiques avec et sans drafter.

    python scripts/speed_summary.py results/qe5/gpu0 --base fp16
Le drafter d'une configuration « X_e4b » est comparé à « X » (même cible, sans drafter).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def run_order(key: str) -> tuple[bool, int]:
    """fr_b1, fr_b8, fr_b32, puis en_b1..."""
    lang, batch = key.split("_b")
    return lang != "fr", int(batch)


def same_output(run: dict, plain: dict) -> float | None:
    """Part des réponses (batch 1) identiques mot pour mot, en moyenne sur les langues."""
    shares = []
    for key in ("fr_b1", "en_b1"):
        if key in run and key in plain:
            a, b = run[key]["texts"], plain[key]["texts"]
            common = a.keys() & b.keys()
            shares.append(sum(a[k] == b[k] for k in common) / len(common))
    return sum(shares) / len(shares) if shares else None


def summary(results: dict[str, dict], base: str) -> str:
    runs = {name: r["runs"] for name, r in results.items()}
    keys = sorted({k for r in runs.values() for k in r}, key=run_order)
    ref = runs.get(base, {})
    titles = [k.replace("_b", " batch ") for k in keys]
    header = ["Configuration", *titles, "τ FR (batch 1)", "Sortie identique sans drafter"]
    lines = [f"| {' | '.join(header)} |", "|---" * len(header) + "|"]
    for name, run in runs.items():
        cells = [name]
        for k in keys:
            speed = run[k]["tok_per_s"] if k in run else None
            gain = f" (×{speed / ref[k]['tok_per_s']:.2f})" if speed and k in ref and name != base else ""
            cells.append(f"{speed:.1f}{gain}" if speed else "")
        cells.append(str(run.get("fr_b1", {}).get("tau") or ""))
        plain = runs.get(name.rsplit("_", 1)[0]) if results[name].get("drafter") else None
        same = same_output(run, plain) if plain else None
        cells.append("" if same is None else f"{same:.0%}")
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--base", default="fp16")
    args = ap.parse_args()
    results = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.dir.glob("*.json"))}
    print(summary(results, args.base))


if __name__ == "__main__":
    main()

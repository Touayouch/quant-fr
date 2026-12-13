"""Tableau des tests métier : score par tâche et écart apparié avec la référence (IC à 95 % par bootstrap).

python scripts/business_summary.py results/business/qwen3_4b --ref fp16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from quant_fr.business import MAIN_METRIC
from quant_fr.stats import bootstrap, paired_deltas

LABELS = {
    "extraction": "Extraction JSON exacte",
    "docqa": "Questions sur document",
    "tools": "Appel d'outil exact",
    "long": "Info dans un long texte",
}


def cell(scores: dict[str, float], ref: dict[str, float] | None) -> str:
    text = f"{100 * sum(scores.values()) / len(scores):.1f} %"
    if ref:
        mean, low, high = bootstrap(list(paired_deltas(ref, scores).values()))
        text += f" ({100 * mean:+.1f} pt [{100 * low:+.1f} ; {100 * high:+.1f}])"
    return text


def table(runs: dict[str, dict], ref: str) -> str:
    names = [ref] + [n for n in runs if n != ref]
    lines = [f"| Tâche | {' | '.join(names)} |", "|---" * (len(names) + 1) + "|"]
    for task, metric in MAIN_METRIC.items():
        scores = {n: {k: s[metric] for k, s in runs[n]["scores"][task].items()} for n in names}
        cells = [cell(scores[n], scores[ref] if n != ref else None) for n in names]
        lines.append(f"| {LABELS[task]} | {' | '.join(cells)} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--ref", default="fp16")
    args = ap.parse_args()
    runs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.dir.glob("*.json"))}
    print(table(runs, args.ref))


if __name__ == "__main__":
    main()

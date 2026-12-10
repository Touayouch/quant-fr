"""Tableau des tests métier : score par tâche et écart apparié avec la référence (IC 95 % par bootstrap).

    python scripts/business_summary.py results/business/qwen3_4b --ref fp16
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quant_fr.stats import bootstrap, paired_deltas  # noqa: E402

MAIN = {"extraction": "exact", "docqa": "correct", "tools": "args", "long": "correct"}
LABEL = {"extraction": "Extraction JSON exacte", "docqa": "Questions sur document", "tools": "Appel d'outil exact",
         "long": "Info dans un long texte"}


def table(runs: dict[str, dict], ref: str) -> str:
    tasks = [t for t in MAIN if any(t in r["scores"] for r in runs.values())]
    names = [ref] + [n for n in runs if n != ref] if ref in runs else list(runs)
    lines = ["| Tâche | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for task in tasks:
        cells = []
        for n in names:
            sc = runs[n]["scores"].get(task)
            if not sc:
                cells.append("")
                continue
            vals = {k: v[MAIN[task]] for k, v in sc.items()}
            cell = f"{100 * sum(vals.values()) / len(vals):.1f} %"
            if n != ref and ref in runs and task in runs[ref]["scores"]:
                base = {k: v[MAIN[task]] for k, v in runs[ref]["scores"][task].items()}
                d = paired_deltas(base, vals)
                if d:
                    mean, lo, hi = bootstrap(list(d.values()))
                    cell += f" ({100 * mean:+.1f} pt [{100 * lo:+.1f} ; {100 * hi:+.1f}])"
            cells.append(cell)
        lines.append(f"| {LABEL[task]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--ref", default="fp16")
    args = ap.parse_args()
    runs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(args.dir).glob("*.json"))}
    print(table(runs, args.ref))


if __name__ == "__main__":
    main()

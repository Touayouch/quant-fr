"""Écart de chaque modèle avec une référence (16 bits par défaut), en FR, en EN, et différence FR − EN (IC à 95 %).

python scripts/compare.py results/qe1/4b --ref fp16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from quant_fr.stats import bootstrap, merge_seeds, paired_deltas

HEADER = (
    "| Mesure | Modèle | Référence FR | Référence EN | Écart FR | Écart EN | Écart FR − écart EN |\n"
    "|---|---|---|---|---|---|---|"
)


def with_ci(deltas: dict[str, float]) -> str:
    mean, low, high = bootstrap(list(deltas.values()))
    return f"{mean:+.4f} [{low:+.4f} ; {high:+.4f}]"


def table(ref: dict, runs: dict[str, dict]) -> str:
    lines = [HEADER]
    for metric, by_lang in ref.items():
        base = {lang: f"{sum(s.values()) / len(s):.4f}" for lang, s in by_lang.items()}
        for name, run in runs.items():
            scores = run.get(metric, {})
            deltas = {lang: paired_deltas(by_lang[lang], scores[lang]) for lang in by_lang if lang in scores}
            cells = [metric, name]
            cells += [base.get(lang, "—") for lang in ("fr", "en")]
            cells += [with_ci(deltas[lang]) if lang in deltas else "—" for lang in ("fr", "en")]
            cells.append(with_ci(paired_deltas(deltas["en"], deltas["fr"])) if len(deltas) == 2 else "—")
            lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--ref", default="fp16")
    ap.add_argument("--merge-seeds", action="store_true", help="moyenne par item des tirages nom_s0, nom_s1...")
    ap.add_argument("--skip", nargs="*", default=[], help="modèles à laisser de côté")
    args = ap.parse_args()

    files = [p for p in sorted(args.dir.glob("*.json")) if p.stem != "ref"]
    runs = {p.stem: json.loads(p.read_text(encoding="utf-8"))["scores"] for p in files}
    if args.merge_seeds:
        runs = merge_seeds(runs)
    ref = runs.pop(args.ref)
    print(table(ref, {name: run for name, run in runs.items() if name not in args.skip}))


if __name__ == "__main__":
    main()

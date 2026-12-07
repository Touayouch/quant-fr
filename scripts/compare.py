"""Écart de chaque modèle quantifié avec la version 16 bits, en FR, en EN, et différence FR − EN (IC à 95 %).

    python scripts/compare.py results/qe1/4b --ref fp16
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quant_fr.stats import bootstrap, paired_deltas  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--ref", default="fp16")
args = ap.parse_args()

runs = {p.stem: json.loads(p.read_text(encoding="utf-8"))["scores"] for p in sorted(Path(args.dir).glob("*.json")) if p.stem != "ref"}
ref = runs.pop(args.ref)


def fmt(values: list[float]) -> str:
    m, lo, hi = bootstrap(values)
    return f"{m:+.4f} [{lo:+.4f} ; {hi:+.4f}]"


print("| Mesure | Modèle | 16 bits FR | 16 bits EN | Écart FR | Écart EN | Écart FR − écart EN |\n|---|---|---|---|---|---|---|")
for metric, by_lang in ref.items():
    for name, run in runs.items():
        langs = [lang for lang in by_lang if lang in run.get(metric, {})]
        d = {lang: paired_deltas(by_lang[lang], run[metric][lang]) for lang in langs}
        base = [f"{sum(by_lang[x].values()) / len(by_lang[x]):.4f}" if x in by_lang else "—" for x in ("fr", "en")]
        cells = [fmt(list(d[x].values())) if x in d else "—" for x in ("fr", "en")]
        gap = fmt(list(paired_deltas(d["en"], d["fr"]).values())) if len(d) == 2 else "—"
        print(f"| {metric} | {name} | {' | '.join(base + cells)} | {gap} |")

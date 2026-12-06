"""Tableau de synthèse : chargement, débit et accord avec la référence 16 bits.

    python scripts/summarize.py results/q0 --ref fp16
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quant_fr.agreement import agreement  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--ref", default="fp16")
args = ap.parse_args()

runs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(args.dir).glob("*.json"))}
runs = {k: r for k, r in runs.items() if "ok" in r}
ref = runs.get(args.ref, {})
print("| Modèle | Chargé | Langue | tok/s | Réponses identiques | Préfixe commun |\n|---|---|---|---|---|---|")
for name, r in runs.items():
    if not r["ok"]:
        print(f"| {name} | non | | | | |")
        continue
    for lang in ("fr", "en"):
        a = None
        if ref.get("ok") and ref[lang]["token_ids"].keys() == r[lang]["token_ids"].keys() and "8b" not in name:
            a = agreement(ref[lang]["token_ids"], r[lang]["token_ids"])
        cells = f"{a['identical']:.1%} | {a['prefix']:.1%}" if a else "— | —"
        print(f"| {name} | oui | {lang} | {r[lang]['tok_per_s']} | {cells} |")

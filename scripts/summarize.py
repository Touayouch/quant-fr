"""Tableau des sorties de vllm_check.py : chargement, débit et accord avec la référence 16 bits.

python scripts/summarize.py results/q0 --ref fp16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from quant_fr.agreement import agreement


def row(name: str, lang: str, run: dict, ref: dict | None) -> str:
    identical = prefix = "—"
    if ref and "8b" not in name:  # la référence est un 4B
        a = agreement(ref[lang]["token_ids"], run[lang]["token_ids"])
        identical, prefix = f"{a['identical']:.1%}", f"{a['prefix']:.1%}"
    return f"| {name} | oui | {lang} | {run[lang]['tok_per_s']} | {identical} | {prefix} |"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--ref", default="fp16")
    args = ap.parse_args()

    runs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.dir.glob("*.json"))}
    runs = {name: run for name, run in runs.items() if "ok" in run}
    ref = runs.get(args.ref)
    if ref and not ref["ok"]:
        ref = None

    print("| Modèle | Chargé | Langue | tok/s | Réponses identiques | Préfixe commun |\n|---|---|---|---|---|---|")
    for name, run in runs.items():
        if run["ok"]:
            print("\n".join(row(name, lang, run, ref) for lang in ("fr", "en")))
        else:
            print(f"| {name} | non | | | | |")


if __name__ == "__main__":
    main()

"""Extrait un petit jeu de calibration des sorties locales d'EAGLE-FR (tirage fixe, même arborescence de shards).

    python scripts/prepare_calib.py ../eagle-fr/results/kaggle data/calib --n 2048
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quant_fr.calib import SHARD_DIRS, select  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--n", type=int, default=2048, help="dialogues par langue")
args = ap.parse_args()

for lang, name in SHARD_DIRS.items():
    path = Path(args.out) / name / "shard_00000.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [r | {"finish_reason": "stop"} for r in select(args.src, lang, args.n)]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"=> {path} : {len(rows)} dialogues, {path.stat().st_size / 1e6:.1f} Mo")

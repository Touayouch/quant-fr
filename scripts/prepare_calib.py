"""Extrait un petit jeu de calibration des sorties d'EAGLE-FR (tirage fixe, même arborescence de shards).

python scripts/prepare_calib.py ../eagle-fr/results/kaggle data/calib --n 2048
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from quant_fr.calib import SHARD_DIRS, select


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=2048, help="dialogues par langue")
    args = ap.parse_args()

    for lang, name in SHARD_DIRS.items():
        path = args.out / name / "shard_00000.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = select(args.src, lang, args.n)
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r | {"finish_reason": "stop"}, ensure_ascii=False) + "\n")
        print(f"=> {path} : {len(rows)} dialogues, {path.stat().st_size / 1e6:.1f} Mo")


if __name__ == "__main__":
    main()

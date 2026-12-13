"""Écrit des questions sur de longs documents, au format attendu par load_test.py --prompts.

python scripts/long_prompts.py --tokens 2000 --n 66 --out rag.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from quant_fr import business, evalsets

DEPTHS = (0.1, 0.5, 0.9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=2000, help="longueur approximative d'un document")
    ap.add_argument("--n", type=int, default=66)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    articles = list(evalsets.news_documents("fr").values())
    items = business.long_context(articles, lengths=(args.tokens,), depths=DEPTHS, per_cell=-(-args.n // len(DEPTHS)))
    with args.out.open("w", encoding="utf-8") as f:
        for it in items[: args.n]:
            f.write(json.dumps({"prompt": it["prompt"]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

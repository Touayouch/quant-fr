"""Renote les réponses enregistrées par business_eval.py, sans GPU (après une correction de la notation).

    python scripts/business_rescore.py results/business/*/*.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quant_fr import business  # noqa: E402


def main() -> None:
    gold = {it["id"]: it["gold"] for make in (business.extraction, business.docqa, business.tools) for it in make()}
    for path in map(Path, sys.argv[1:]):
        res = json.loads(path.read_text(encoding="utf-8"))
        changed = 0
        for task in ("extraction", "docqa", "tools"):  # « long » dépend des articles de presse : non renoté
            for key, text in res["outputs"].get(task, {}).items():
                new = business.SCORERS[task](text, gold[key])
                changed += new != res["scores"][task][key]
                res["scores"][task][key] = new
        path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{path} : {changed} cas renotés")


if __name__ == "__main__":
    main()

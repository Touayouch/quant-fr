"""Tests métier en français (quant_fr.business) avec vLLM : un modèle par appel, un score par cas.

    python scripts/business_eval.py --name fp16 --model Qwen/Qwen3-4B --out results/business/qwen3_4b

Greedy, sans raisonnement. Les réponses sont gardées : elles peuvent être relues, ou renotées sans GPU.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from vllm import LLM, SamplingParams

from quant_fr import business, evalsets

MAX_TOKENS = {"extraction": 256, "docqa": 128, "tools": 256, "long": 32}
CHAT_MARGIN = 64  # tokens ajoutés par le modèle de chat


def load_cases(task: str) -> list[dict]:
    if task == "long":
        articles = list(evalsets.news_documents("fr").values())
        return business.long_context(articles, lengths=(2000, 4000, 6500))
    return {"extraction": business.extraction, "docqa": business.docqa, "tools": business.tools}[task]()


def ask(llm: LLM, task: str, cases: list[dict]) -> dict[str, str]:
    outs = llm.chat(
        [[{"role": "user", "content": case["prompt"]}] for case in cases],
        SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS[task]),
        chat_template_kwargs={"enable_thinking": False},
        tools=business.TOOLS if task == "tools" else None,
        use_tqdm=False,
    )
    return {case["id"]: o.outputs[0].text for case, o in zip(cases, outs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tp", type=int, default=1, help="nombre de GPU")
    ap.add_argument("--tokenizer-mode", default="auto")
    ap.add_argument("--text-only", action="store_true", help="modèle multimodal : pas de mémoire pour les images")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--tasks", nargs="+", default=list(business.SCORERS), choices=list(business.SCORERS))
    ap.add_argument("--limit", type=int, help="petit test : nombre de cas par tâche")
    args = ap.parse_args()

    llm = LLM(
        model=args.model,
        revision=args.revision,
        dtype="float16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.88,
        tensor_parallel_size=args.tp,
        tokenizer_mode=args.tokenizer_mode,
        seed=0,
        **({"limit_mm_per_prompt": {"image": 0}} if args.text_only else {}),
    )
    tok = llm.get_tokenizer()
    res: dict = {"name": args.name, "model": args.model, "scores": {}, "outputs": {}, "skipped": []}
    args.out.mkdir(parents=True, exist_ok=True)

    for task in args.tasks:
        room = args.max_model_len - MAX_TOKENS[task] - CHAT_MARGIN
        cases = []
        for case in load_cases(task)[: args.limit]:
            if len(tok.encode(case["prompt"])) <= room:
                cases.append(case)
            else:
                res["skipped"].append(case["id"])

        t0 = time.time()
        outputs = ask(llm, task, cases)
        scores = {case["id"]: business.SCORERS[task](outputs[case["id"]], case["gold"]) for case in cases}
        res["outputs"][task], res["scores"][task] = outputs, scores

        metric = business.MAIN_METRIC[task]
        mean = sum(s[metric] for s in scores.values()) / len(scores)
        print(
            f"=> {args.name} {task} : {metric} {mean:.3f} sur {len(scores)} cas ({time.time() - t0:.0f} s)",
            flush=True,
        )
        (args.out / f"{args.name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

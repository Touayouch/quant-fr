"""Tests métier en français (src/quant_fr/business.py) avec vLLM : un modèle par appel, un score par cas.

    python scripts/business_eval.py --name fp16 --model Qwen/Qwen3-4B --out results/business/qwen3_4b
    python scripts/business_eval.py --name quant_fr --model /chemin/ministral_8b_gptq_mix_n512 --tokenizer-mode hf --text-only ...
Greedy, non-thinking. Les sorties brutes sont gardées pour relecture.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quant_fr import business, evalsets  # noqa: E402

MAX_TOKENS = {"extraction": 256, "docqa": 128, "tools": 256, "long": 32}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--tokenizer-mode", default="auto")
    ap.add_argument("--text-only", action="store_true")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--tasks", nargs="+", default=list(business.SCORERS))
    ap.add_argument("--limit", type=int, help="petit test : nombre de cas par tâche")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    kw = dict(model=args.model, dtype="float16", max_model_len=args.max_model_len, gpu_memory_utilization=0.88,
              tensor_parallel_size=args.tp, tokenizer_mode=args.tokenizer_mode, revision=args.revision, seed=0)
    if args.text_only:
        kw["limit_mm_per_prompt"] = {"image": 0}
    t0 = time.time()
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    res: dict = {"name": args.name, "model": args.model, "load_seconds": round(time.time() - t0, 1),
                 "scores": {}, "outputs": {}, "prompt_tokens": {}}

    sets = {"extraction": business.extraction, "docqa": business.docqa, "tools": business.tools}
    for task in args.tasks:
        if task == "long":
            filler = list(evalsets.news_documents("fr", sentences=10).values())
            items = business.long_context(filler, lengths=(2000, 4000, 6500))
        else:
            items = sets[task]()
        items = items[: args.limit] if args.limit else items
        too_long = [it["id"] for it in items
                    if len(tok.encode(it["prompt"])) + MAX_TOKENS[task] + 64 > args.max_model_len]
        if too_long:  # trop long pour le contexte : écarté et compté à part
            res.setdefault("skipped", []).extend(too_long)
            items = [it for it in items if it["id"] not in set(too_long)]
        convs = [[{"role": "user", "content": it["prompt"]}] for it in items]
        sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS[task])
        extra = {"tools": business.TOOLS} if task == "tools" else {}
        t = time.time()
        outs = llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False, **extra)
        scorer = business.SCORERS[task]
        res["scores"][task], res["outputs"][task] = {}, {}
        for it, o in zip(items, outs):
            text = o.outputs[0].text
            res["scores"][task][it["id"]] = scorer(text, it["gold"])
            res["outputs"][task][it["id"]] = text
            res["prompt_tokens"][it["id"]] = len(o.prompt_token_ids)
        main_metric = {"extraction": "exact", "docqa": "correct", "tools": "args", "long": "correct"}[task]
        vals = [s[main_metric] for s in res["scores"][task].values()]
        print(f"=> {args.name} {task} : {main_metric} {sum(vals) / len(vals):.3f} sur {len(vals)} cas "
              f"({time.time() - t:.0f} s)", flush=True)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{args.name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

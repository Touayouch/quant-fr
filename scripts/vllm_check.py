"""Charge un modèle dans vLLM et répond en greedy au 1er tour de MT-Bench, en FR et en EN.

python scripts/vllm_check.py --name awq_public --model Qwen/Qwen3-4B-AWQ --out results/q0
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import torch
import vllm
from vllm import LLM, SamplingParams

from quant_fr import evalsets


def answer(llm: LLM, lang: str, max_tokens: int) -> dict:
    prompts = evalsets.mt_bench(lang)
    t0 = time.time()
    outs = llm.chat(
        [[{"role": "user", "content": p}] for p in prompts.values()],
        SamplingParams(temperature=0.0, max_tokens=max_tokens),
        chat_template_kwargs={"enable_thinking": False},
        use_tqdm=False,
    )
    seconds = time.time() - t0
    ids = {k: list(o.outputs[0].token_ids) for k, o in zip(prompts, outs)}
    return {
        "tok_per_s": round(sum(map(len, ids.values())) / seconds, 1),
        "token_ids": ids,
        "texts": {k: o.outputs[0].text for k, o in zip(prompts, outs)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out", type=Path, default=Path("results/q0"))
    args = ap.parse_args()

    res: dict = {
        "name": args.name,
        "model": args.model,
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "max_new_tokens": args.max_new_tokens,
        "ok": False,
    }
    try:
        t0 = time.time()
        llm = LLM(model=args.model, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
        res["load_seconds"] = round(time.time() - t0, 1)
        for lang in evalsets.LANGS:
            res[lang] = answer(llm, lang, args.max_new_tokens)
            print(f"=> {args.name} {lang} : {res[lang]['tok_per_s']} tok/s", flush=True)
        res["ok"] = True
    except Exception:  # un format non supporté est un résultat : on le note au lieu de s'arrêter
        res["error"] = traceback.format_exc()[-4000:]
        print(f"=> {args.name} : ÉCHEC\n{res['error']}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    raise SystemExit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

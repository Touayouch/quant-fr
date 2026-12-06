"""Charge un modèle dans vLLM et répond en greedy au 1er tour de MT-Bench, en FR et en EN.

    /tmp/vllm_env/bin/python scripts/vllm_check.py --name awq_public --model Qwen/Qwen3-4B-AWQ --out results/q0
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
import urllib.request
from pathlib import Path

MT_BENCH_EN_URL = "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl"
MT_BENCH_FR_REPO = "bofenghuang/mt-bench-french"


def first_turns(lang: str) -> dict[str, str]:
    if lang == "fr":
        from huggingface_hub import hf_hub_download

        text = Path(hf_hub_download(MT_BENCH_FR_REPO, "question.jsonl", repo_type="dataset")).read_text(encoding="utf-8")
    else:
        text = urllib.request.urlopen(MT_BENCH_EN_URL, timeout=60).read().decode("utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return {str(r["question_id"]): r["turns"][0] for r in rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out", default="results/q0")
    args = ap.parse_args()

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    out = Path(args.out) / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res: dict = {"name": args.name, "model": args.model, "vllm": vllm.__version__, "torch": torch.__version__,
                 "gpu": torch.cuda.get_device_name(0), "max_new_tokens": args.max_new_tokens, "ok": False}
    try:
        t0 = time.time()
        llm = LLM(model=args.model, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
        res["load_seconds"] = round(time.time() - t0, 1)
        sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
        for lang in ("fr", "en"):
            prompts = first_turns(lang)
            t0 = time.time()
            outs = llm.chat([[{"role": "user", "content": p}] for p in prompts.values()], sp,
                            chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
            sec = time.time() - t0
            ids = {k: list(o.outputs[0].token_ids) for k, o in zip(prompts, outs)}
            res[lang] = {"tok_per_s": round(sum(map(len, ids.values())) / sec, 1), "token_ids": ids,
                         "texts": {k: o.outputs[0].text for k, o in zip(prompts, outs)}}
            print(f"=> {args.name} {lang} : {res[lang]['tok_per_s']} tok/s", flush=True)
        res["ok"] = True
    except Exception:
        res["error"] = traceback.format_exc()[-4000:]
        print(f"=> {args.name} : ÉCHEC\n{res['error']}", flush=True)
    out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    raise SystemExit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

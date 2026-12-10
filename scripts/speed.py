"""Q-E5 : vitesse réelle avec vLLM d'une cible (16 bits ou 4 bits), avec ou sans drafter EAGLE-FR.

    python scripts/speed.py --name fp16 --target Qwen/Qwen3-4B --out results/qe5
    python scripts/speed.py --name q4_e4b --target /chemin/qwen3_4b_gptq_mix_n512 --drafter /chemin/drafter --out results/qe5

Un appel = une configuration = un processus (vLLM libère mal la mémoire GPU entre deux modèles).
MT-Bench 1er tour, FR et EN, greedy, non-thinking. Pour chaque taille de batch :
tokens/s = tokens générés / temps mur ; τ = 1 + tokens acceptés / drafts (compteurs vLLM).
Les textes du batch 1 sont gardés : avec et sans drafter, la sortie doit être la même (décodage sans perte).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quant_fr import evalsets  # noqa: E402


def spec_counters(llm) -> dict:
    out: dict = {}
    for m in llm.get_metrics():
        if "spec_decode" in m.name and isinstance(getattr(m, "value", None), (int, float)):
            out[m.name] = m.value
    return out


def tau_from(before: dict, after: dict) -> float | None:
    def delta(suffix: str) -> float | None:
        for name, value in after.items():
            if name.endswith(suffix):
                return value - before.get(name, 0)
        return None

    drafts, accepted = delta("num_drafts"), delta("num_accepted_tokens")
    return round(1.0 + accepted / drafts, 4) if drafts else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--drafter", help="dossier du drafter EAGLE-3 ; absent = cible seule")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--n-per-lang", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--langs", nargs="+", default=["fr", "en"])
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {"name": args.name, "target": args.target, "drafter": args.drafter,
                 "k": args.k if args.drafter else None, "vllm": vllm.__version__,
                 "gpu": torch.cuda.get_device_name(0), "max_new_tokens": args.max_new_tokens, "runs": {}}
    kw = dict(model=args.target, dtype="float16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, disable_log_stats=False, seed=0)
    if args.drafter:
        kw["speculative_config"] = {"method": "eagle3", "model": args.drafter, "num_speculative_tokens": args.k}
    t0 = time.time()
    try:
        llm = LLM(**kw)
    except Exception:
        res["load_error"] = traceback.format_exc()[-4000:]
        (out / f"{args.name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(res["load_error"])
        raise SystemExit(1)
    res["load_seconds"] = round(time.time() - t0, 1)

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

    def chat(prompts: list[str]):
        return llm.chat([[{"role": "user", "content": p}] for p in prompts], sp,
                        chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)

    chat(["Bonjour, présente-toi en une phrase.", "Hello, introduce yourself in one sentence."])  # chauffe

    for lang in args.langs:
        items = list(evalsets.mt_bench(lang).items())[: args.n_per_lang]
        prompts = [p for _, p in items]
        for bs in args.batch_sizes:
            before = spec_counters(llm)
            texts, n_tok = [], 0
            t = time.time()
            for i in range(0, len(prompts), bs):
                for o in chat(prompts[i:i + bs]):
                    texts.append(o.outputs[0].text)
                    n_tok += len(o.outputs[0].token_ids)
            sec = time.time() - t
            run = {"n_prompts": len(prompts), "batch": bs, "seconds": round(sec, 1), "tokens": n_tok,
                   "tok_per_s": round(n_tok / sec, 2), "tau": tau_from(before, spec_counters(llm))}
            if bs == 1:
                run["texts"] = dict(zip([k for k, _ in items], texts))
            res["runs"][f"{lang}_b{bs}"] = run
            print(f"=> {args.name} {lang} batch {bs} : {run['tok_per_s']} tokens/s, τ {run['tau']}", flush=True)
            (out / f"{args.name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

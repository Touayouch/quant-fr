"""Vitesse de vLLM pour une cible (16 bits ou 4 bits), avec ou sans drafter EAGLE-3.

    python scripts/speed.py --name fp16 --target Qwen/Qwen3-4B --out results/qe5
    python scripts/speed.py --name q4_e4b --target models/qwen3_4b_gptq_mix_n512 --drafter drafter --out results/qe5

Un appel mesure une configuration : vLLM libère mal la mémoire du GPU entre deux modèles.
MT-Bench 1er tour, FR et EN, greedy, sans raisonnement. Pour chaque taille de batch :
tokens/s = tokens générés / temps mur ; τ = 1 + tokens acceptés / drafts (compteurs de vLLM).
Les textes du batch 1 sont gardés, pour comparer les sorties avec et sans drafter.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from quant_fr import evalsets


def spec_counters(llm) -> dict[str, float]:
    """Compteurs cumulés du décodage spéculatif (vide sans drafter)."""
    return {
        m.name: m.value
        for m in llm.get_metrics()
        if "spec_decode" in m.name and isinstance(getattr(m, "value", None), (int, float))
    }


def tau_from(before: dict[str, float], after: dict[str, float]) -> float | None:
    def delta(suffix: str) -> float:
        return sum(value - before.get(name, 0) for name, value in after.items() if name.endswith(suffix))

    drafts = delta("num_drafts")
    return round(1 + delta("num_accepted_tokens") / drafts, 4) if drafts else None


def generate(llm, prompts: list[str], max_tokens: int) -> list:
    from vllm import SamplingParams

    outs = llm.chat(
        [[{"role": "user", "content": p}] for p in prompts],
        SamplingParams(temperature=0.0, max_tokens=max_tokens),
        chat_template_kwargs={"enable_thinking": False},
        use_tqdm=False,
    )
    return [o.outputs[0] for o in outs]


def measure(llm, questions: dict[str, str], batch: int, max_tokens: int) -> dict:
    prompts = list(questions.values())
    before = spec_counters(llm)
    t0 = time.time()
    answers = []
    for i in range(0, len(prompts), batch):
        answers += generate(llm, prompts[i : i + batch], max_tokens)
    seconds = time.time() - t0
    tokens = sum(len(a.token_ids) for a in answers)
    run = {
        "n_prompts": len(prompts),
        "batch": batch,
        "seconds": round(seconds, 1),
        "tokens": tokens,
        "tok_per_s": round(tokens / seconds, 2),
        "tau": tau_from(before, spec_counters(llm)),
    }
    if batch == 1:
        run["texts"] = {k: a.text for k, a in zip(questions, answers)}
    return run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--drafter", help="dossier du drafter EAGLE-3 ; absent = cible seule")
    ap.add_argument("--k", type=int, default=3, help="tokens proposés à chaque étape")
    ap.add_argument("--n-per-lang", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--langs", nargs="+", default=list(evalsets.LANGS))
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch
    import vllm

    options = {}
    if args.drafter:
        options["speculative_config"] = {
            "method": "eagle3",
            "model": args.drafter,
            "num_speculative_tokens": args.k,
        }
    t0 = time.time()
    llm = vllm.LLM(
        model=args.target,
        dtype="float16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem,
        disable_log_stats=False,
        seed=0,
        **options,
    )
    res: dict = {
        "name": args.name,
        "target": args.target,
        "drafter": args.drafter,
        "k": args.k if args.drafter else None,
        "vllm": vllm.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "max_new_tokens": args.max_new_tokens,
        "load_seconds": round(time.time() - t0, 1),
        "runs": {},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    generate(
        llm, ["Bonjour, présente-toi en une phrase.", "Hello, introduce yourself in one sentence."], 256
    )  # chauffe

    for lang in args.langs:
        questions = dict(list(evalsets.mt_bench(lang).items())[: args.n_per_lang])
        for batch in args.batch_sizes:
            run = measure(llm, questions, batch, args.max_new_tokens)
            res["runs"][f"{lang}_b{batch}"] = run
            print(f"=> {args.name} {lang} batch {batch} : {run['tok_per_s']} tokens/s, τ {run['tau']}", flush=True)
            (args.out / f"{args.name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

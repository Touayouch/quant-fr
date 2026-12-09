"""Évalue un modèle avec vLLM, en FR et en EN, et garde un score par item (pour des comparaisons appariées).

    python scripts/evaluate.py --name fp16 --model Qwen/Qwen3-4B --out results/qe1/4b --write-ref
    python scripts/evaluate.py --name awq_public --model Qwen/Qwen3-4B-AWQ --out results/qe1/4b

Mesures :
- nll : perte moyenne par token sur des articles de presse (WMT14, textes parallèles) ;
- agree : part des tokens de la réponse 16 bits que le modèle choisirait aussi (MT-Bench, réponse imposée) ;
- belebele, mmlu : questions à choix multiples ;
- chrf : traduction EN -> FR.
--write-ref (modèle 16 bits, à lancer en premier) écrit les réponses de référence. Sa propre valeur
d'accord donne le bruit numérique de la mesure.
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--out", required=True)
    ap.add_argument("--write-ref", action="store_true")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--tokenizer-mode", default="auto", help="hf pour les modèles Mistral : on utilise leur modèle de chat Jinja")
    ap.add_argument("--text-only", action="store_true", help="modèle multimodal : pas de mémoire réservée aux images")
    ap.add_argument("--limit", type=int, help="petit test : nombre d'items par jeu")
    args = ap.parse_args()

    import torch
    import vllm
    from sacrebleu.metrics import CHRF
    from vllm import LLM, SamplingParams

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ref_path = out / "ref.json"
    res: dict = {"name": args.name, "model": args.model, "revision": args.revision, "tokenizer_mode": args.tokenizer_mode, "vllm": vllm.__version__,
                 "torch": torch.__version__, "datasets": evalsets.REVISIONS, "scores": {}, "errors": {}}
    # Petits lots : les logprobs de prompt demandent une ligne de 151k valeurs par token.
    llm = LLM(model=args.model, revision=args.revision, dtype="float16", max_model_len=4096, max_num_batched_tokens=2048,
              gpu_memory_utilization=0.75, tensor_parallel_size=args.tp, seed=0, tokenizer_mode=args.tokenizer_mode,
              **({"limit_mm_per_prompt": {"image": 0}} if args.text_only else {}))
    tok = llm.get_tokenizer()

    def cut(d: dict) -> dict:
        return dict(list(d.items())[: args.limit]) if args.limit else d

    def ids(prompt: str) -> list[int]:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        return tok(text, add_special_tokens=False)["input_ids"]

    def generate(prompts: list[list[int]], **kw):
        return llm.generate([{"prompt_token_ids": p} for p in prompts], SamplingParams(temperature=0.0, **kw), use_tqdm=False)

    def forced(seqs: list[list[int]], starts: list[int]) -> list[list]:
        """Logprob et rang de chaque token imposé, à partir de la position `start` (>= 1)."""
        outs = generate(seqs, max_tokens=1, prompt_logprobs=1)
        return [[o.prompt_logprobs[i][s[i]] for i in range(start, len(s))] for o, s, start in zip(outs, seqs, starts)]

    def nll(lang: str) -> dict:
        docs = cut(evalsets.news_documents(lang))
        seqs = [tok(t, add_special_tokens=False)["input_ids"] for t in docs.values()]
        return {k: -sum(x.logprob for x in lp) / len(lp) for k, lp in zip(docs, forced(seqs, [1] * len(seqs)))}

    def agree(lang: str) -> dict:
        ref = json.loads(ref_path.read_text(encoding="utf-8"))[lang]
        lps = forced([r["prompt"] + r["response"] for r in ref.values()], [len(r["prompt"]) for r in ref.values()])
        return {k: sum(x.rank == 1 for x in lp) / len(lp) for k, lp in zip(ref, lps)}

    def choice(name: str, lang: str) -> dict:
        rows = cut(evalsets.multiple_choice(name, lang))
        outs = generate([ids(r["prompt"]) for r in rows.values()], max_tokens=1, logprobs=20)
        score = {}
        for (k, r), o in zip(rows.items(), outs):
            best: dict[str, float] = {}
            for lp in o.outputs[0].logprobs[0].values():
                letter = (lp.decoded_token or "").strip()
                if letter in ("A", "B", "C", "D"):
                    best[letter] = max(lp.logprob, best.get(letter, float("-inf")))
            score[k] = float(bool(best) and max(best, key=best.get) == r["answer"])
        return score

    def chrf(_: str) -> dict:
        rows = cut(evalsets.translation())
        ask = "Traduis le texte suivant de l'anglais vers le français. Réponds uniquement par la traduction.\n\n"
        outs = generate([ids(ask + r["en"]) for r in rows.values()], max_tokens=512)
        metric = CHRF()
        return {k: metric.sentence_score(o.outputs[0].text.strip(), [r["fr"]]).score for (k, r), o in zip(rows.items(), outs)}

    if args.write_ref:
        ref = {}
        for lang in evalsets.LANGS:
            prompts = {k: ids(p) for k, p in cut(evalsets.mt_bench(lang)).items()}
            outs = generate(list(prompts.values()), max_tokens=256)
            ref[lang] = {k: {"prompt": p, "response": list(o.outputs[0].token_ids)} for (k, p), o in zip(prompts.items(), outs)}
        ref_path.write_text(json.dumps(ref), encoding="utf-8")

    jobs = [("nll", nll), ("agree", agree), ("belebele", lambda lang: choice("belebele", lang)),
            ("mmlu", lambda lang: choice("mmlu", lang)), ("chrf", chrf)]
    for metric, fn in jobs:
        for lang in (("fr",) if metric == "chrf" else evalsets.LANGS):
            t0 = time.time()
            try:
                s = fn(lang)
                res["scores"].setdefault(metric, {})[lang] = s
                print(f"=> {args.name} {metric} {lang} : {sum(s.values()) / len(s):.4f} (n={len(s)}, {time.time() - t0:.0f} s)", flush=True)
            except Exception:
                res["errors"][f"{metric}_{lang}"] = traceback.format_exc()[-3000:]
                print(f"=> {args.name} {metric} {lang} : ÉCHEC\n{res['errors'][f'{metric}_{lang}']}", flush=True)
            (out / f"{args.name}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    raise SystemExit(1 if res["errors"] else 0)


if __name__ == "__main__":
    main()

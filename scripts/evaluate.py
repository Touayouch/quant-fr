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
import time
import traceback
from pathlib import Path

import torch
import vllm
from sacrebleu.metrics import CHRF
from vllm import LLM, SamplingParams

from quant_fr import evalsets

TRANSLATE = "Traduis le texte suivant de l'anglais vers le français. Réponds uniquement par la traduction.\n\n"
METRICS = {
    "nll": evalsets.LANGS,
    "agree": evalsets.LANGS,
    "belebele": evalsets.LANGS,
    "mmlu": evalsets.LANGS,
    "chrf": ("fr",),
}


def best_letter(logprobs: dict) -> str | None:
    """Lettre A à D la plus probable parmi les premiers tokens candidats."""
    best: dict[str, float] = {}
    for lp in logprobs.values():
        letter = (lp.decoded_token or "").strip()
        if letter in ("A", "B", "C", "D"):
            best[letter] = max(lp.logprob, best.get(letter, float("-inf")))
    return max(best, key=best.get) if best else None


class Evaluator:
    def __init__(self, llm: LLM, ref_path: Path, limit: int | None = None):
        self.llm = llm
        self.tok = llm.get_tokenizer()
        self.ref_path = ref_path
        self.limit = limit

    def _first(self, items: dict) -> dict:
        return dict(list(items.items())[: self.limit])

    def _chat_ids(self, prompt: str) -> list[int]:
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _generate(self, prompts: list[list[int]], **sampling):
        params = SamplingParams(temperature=0.0, **sampling)
        return self.llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)

    def _forced(self, seqs: list[list[int]], starts: list[int]) -> list[list]:
        """Logprob et rang de chaque token imposé, à partir de la position `start` (>= 1)."""
        outs = self._generate(seqs, max_tokens=1, prompt_logprobs=1)
        return [
            [o.prompt_logprobs[i][seq[i]] for i in range(start, len(seq))] for o, seq, start in zip(outs, seqs, starts)
        ]

    def write_reference(self) -> None:
        ref = {}
        for lang in evalsets.LANGS:
            prompts = {k: self._chat_ids(p) for k, p in self._first(evalsets.mt_bench(lang)).items()}
            outs = self._generate(list(prompts.values()), max_tokens=256)
            ref[lang] = {
                k: {"prompt": p, "response": list(o.outputs[0].token_ids)} for (k, p), o in zip(prompts.items(), outs)
            }
        self.ref_path.write_text(json.dumps(ref), encoding="utf-8")

    def score(self, metric: str, lang: str) -> dict[str, float]:
        if metric in ("belebele", "mmlu"):
            return self.multiple_choice(metric, lang)
        return {"nll": self.nll, "agree": self.agree, "chrf": self.chrf}[metric](lang)

    def nll(self, lang: str) -> dict[str, float]:
        docs = self._first(evalsets.news_documents(lang))
        seqs = [self.tok(t, add_special_tokens=False)["input_ids"] for t in docs.values()]
        logprobs = self._forced(seqs, [1] * len(seqs))
        return {k: -sum(x.logprob for x in lp) / len(lp) for k, lp in zip(docs, logprobs)}

    def agree(self, lang: str) -> dict[str, float]:
        ref = json.loads(self.ref_path.read_text(encoding="utf-8"))[lang]
        seqs = [r["prompt"] + r["response"] for r in ref.values()]
        logprobs = self._forced(seqs, [len(r["prompt"]) for r in ref.values()])
        return {k: sum(x.rank == 1 for x in lp) / len(lp) for k, lp in zip(ref, logprobs)}

    def multiple_choice(self, name: str, lang: str) -> dict[str, float]:
        rows = self._first(evalsets.multiple_choice(name, lang))
        outs = self._generate([self._chat_ids(r["prompt"]) for r in rows.values()], max_tokens=1, logprobs=20)
        return {k: float(best_letter(o.outputs[0].logprobs[0]) == r["answer"]) for (k, r), o in zip(rows.items(), outs)}

    def chrf(self, _lang: str) -> dict[str, float]:
        rows = self._first(evalsets.translation())
        outs = self._generate([self._chat_ids(TRANSLATE + r["en"]) for r in rows.values()], max_tokens=512)
        metric = CHRF()
        return {
            k: metric.sentence_score(o.outputs[0].text.strip(), [r["fr"]]).score
            for (k, r), o in zip(rows.items(), outs)
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--write-ref", action="store_true")
    ap.add_argument("--tp", type=int, default=1, help="nombre de GPU")
    ap.add_argument("--tokenizer-mode", default="auto", help="hf pour les modèles Mistral (modèle de chat Jinja)")
    ap.add_argument("--text-only", action="store_true", help="modèle multimodal : pas de mémoire pour les images")
    ap.add_argument("--limit", type=int, help="petit test : nombre d'items par jeu")
    args = ap.parse_args()

    # Petits lots : les logprobs de prompt demandent une ligne de 151k valeurs par token.
    llm = LLM(
        model=args.model,
        revision=args.revision,
        dtype="float16",
        max_model_len=4096,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.75,
        tensor_parallel_size=args.tp,
        tokenizer_mode=args.tokenizer_mode,
        seed=0,
        **({"limit_mm_per_prompt": {"image": 0}} if args.text_only else {}),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    evaluator = Evaluator(llm, args.out / "ref.json", args.limit)
    if args.write_ref:
        evaluator.write_reference()

    res: dict = {
        "name": args.name,
        "model": args.model,
        "revision": args.revision,
        "tokenizer_mode": args.tokenizer_mode,
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "datasets": evalsets.REVISIONS,
        "scores": {},
        "errors": {},
    }
    for metric, langs in METRICS.items():
        for lang in langs:
            t0 = time.time()
            # Une mesure qui échoue ne doit pas faire perdre les autres : le calcul dure des heures.
            try:
                scores = evaluator.score(metric, lang)
            except Exception:
                error = traceback.format_exc()[-3000:]
                res["errors"][f"{metric}_{lang}"] = error
                print(f"=> {args.name} {metric} {lang} : ÉCHEC\n{error}", flush=True)
            else:
                res["scores"].setdefault(metric, {})[lang] = scores
                mean = sum(scores.values()) / len(scores)
                print(
                    f"=> {args.name} {metric} {lang} : {mean:.4f} (n={len(scores)}, {time.time() - t0:.0f} s)",
                    flush=True,
                )
            (args.out / f"{args.name}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    raise SystemExit(1 if res["errors"] else 0)


if __name__ == "__main__":
    main()

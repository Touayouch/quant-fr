"""Quantifie un modèle en 4 bits (GPTQ ou AWQ) avec llm-compressor, au format lu par vLLM.

    python scripts/quantize.py --model Qwen/Qwen3-4B --method gptq --calib mix --n 512 \
        --data data/calib --out models/qwen3_4b_gptq
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import llmcompressor
import torch
from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQModifier
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from quant_fr.calib import drop_shared_prefix, select, wikipedia


def calibration_texts(args: argparse.Namespace, tok) -> list[str]:
    if args.source == "wiki":
        return wikipedia(args.calib, args.n, args.seed)
    return [
        tok.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["response"]}],
            tokenize=False,
            enable_thinking=False,
        )
        for r in select(args.data, args.calib, args.n, args.seed)
    ]


def calibration_dataset(args: argparse.Namespace, tok) -> Dataset:
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in calibration_texts(args, tok)]
    ids = [x[: args.max_len] for x in drop_shared_prefix(ids)]
    return Dataset.from_list([{"input_ids": x, "attention_mask": [1] * len(x)} for x in ids])


def load_model(name: str):
    """Modèle en RAM et couches à laisser en 16 bits (llm-compressor n'envoie au GPU que la couche en cours)."""
    ignore = ["lm_head"]
    auto = AutoModelForCausalLM
    if hasattr(AutoConfig.from_pretrained(name), "vision_config"):  # multimodal : on ne quantifie que le texte
        ignore = ["re:.*lm_head", "re:.*vision_tower.*", "re:.*multi_modal_projector.*"]
        auto = AutoModelForImageTextToText
    # bf16 et pas fp16 : les dernières couches de Qwen3 débordent en fp16 pendant la recherche d'échelles d'AWQ.
    return auto.from_pretrained(name, dtype=torch.bfloat16), ignore


def make_recipe(method: str, scheme: str, ignore: list[str]) -> list:
    target = {"targets": "Linear", "scheme": scheme, "ignore": ignore}
    if method == "gptq":
        return [GPTQModifier(**target)]
    return [AWQModifier(ignore=ignore), QuantizationModifier(**target)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", choices=["gptq", "awq"], required=True)
    ap.add_argument("--scheme", default="W4A16", choices=["W4A16", "W4A16_ASYM"])
    ap.add_argument("--calib", choices=["fr", "en", "mix"], default="mix")
    ap.add_argument("--source", choices=["dialogues", "wiki"], default="dialogues")
    ap.add_argument("--n", type=int, default=512, help="nombre de textes de calibration")
    ap.add_argument("--max-len", type=int, default=512, help="longueur maximale d'un texte, en tokens")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", required=True, help="dossier qui contient les dialogues (shards JSONL)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    dataset = calibration_dataset(args, tok)
    model, ignore = load_model(args.model)

    t0 = time.time()
    oneshot(
        model=model,
        processor=tok,
        dataset=dataset,
        recipe=make_recipe(args.method, args.scheme, ignore),
        max_seq_length=args.max_len,
        num_calibration_samples=len(dataset),
        shuffle_calibration_samples=False,
        pipeline="sequential",
    )
    minutes = (time.time() - t0) / 60

    out = Path(args.out)
    model.save_pretrained(out, save_compressed=True)
    tok.save_pretrained(out)
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    info = vars(args) | {
        "minutes": round(minutes, 1),
        "calib_tokens": sum(len(x) for x in dataset["input_ids"]),
        "llmcompressor": llmcompressor.__version__,
        "torch": torch.__version__,
        "gpu_peak_gb": peak and round(peak, 2),
        "size_gb": round(sum(f.stat().st_size for f in out.glob("*.safetensors")) / 1e9, 3),
    }
    (out / "quant_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("=> quantifié :", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()

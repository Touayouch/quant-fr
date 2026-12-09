"""Quantifie un modèle en 4 bits (GPTQ ou AWQ) avec llm-compressor, au format lu par vLLM.

    python scripts/quantize.py --model Qwen/Qwen3-4B --method gptq --calib mix --n 16 \
        --data /kaggle/input --out /tmp/q/gptq
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quant_fr.calib import select, wikipedia  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", choices=["gptq", "awq"], required=True)
    ap.add_argument("--scheme", default="W4A16", choices=["W4A16", "W4A16_ASYM"])
    ap.add_argument("--calib", choices=["fr", "en", "mix"], default="mix")
    ap.add_argument("--source", choices=["dialogues", "wiki"], default="dialogues")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", required=True, help="dossier qui contient les shards EAGLE-FR")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import llmcompressor
    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.gptq import GPTQModifier
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.modifiers.transform.awq import AWQModifier
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    if args.source == "wiki":
        texts = wikipedia(args.calib, args.n, args.seed)
    else:
        texts = [tok.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["response"]}],
            tokenize=False, enable_thinking=False) for r in select(args.data, args.calib, args.n, args.seed)]
    rows = [dict(tok(t, add_special_tokens=False, truncation=True, max_length=args.max_len)) for t in texts]

    # Poids en RAM : llm-compressor ne place sur le GPU que la couche en cours.
    # bf16 et pas fp16 : les dernières couches de Qwen3 débordent en fp16 pendant la recherche AWQ (Q0).
    # Modèle multimodal (Ministral 3) : seule la partie texte est quantifiée, la partie image reste en 16 bits.
    multimodal = hasattr(AutoConfig.from_pretrained(args.model), "vision_config")
    auto = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    model = auto.from_pretrained(args.model, dtype=torch.bfloat16)
    ignore = ["re:.*lm_head", "re:.*vision_tower.*", "re:.*multi_modal_projector.*"] if multimodal else ["lm_head"]
    target = dict(targets="Linear", scheme=args.scheme, ignore=ignore)
    recipe = [GPTQModifier(**target)] if args.method == "gptq" else [AWQModifier(ignore=ignore), QuantizationModifier(**target)]

    t0 = time.time()
    oneshot(model=model, processor=tok, dataset=Dataset.from_list(rows), recipe=recipe, max_seq_length=args.max_len,
            num_calibration_samples=len(rows), shuffle_calibration_samples=False, pipeline="sequential")
    minutes = (time.time() - t0) / 60
    model.save_pretrained(args.out, save_compressed=True)
    tok.save_pretrained(args.out)

    info = vars(args) | {
        "minutes": round(minutes, 1), "calib_tokens": sum(len(r["input_ids"]) for r in rows), "llmcompressor": llmcompressor.__version__, "torch": torch.__version__,
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
        "size_gb": round(sum(f.stat().st_size for f in Path(args.out).glob("*.safetensors")) / 1e9, 3),
    }
    (Path(args.out) / "quant_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("=> quantifié :", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()

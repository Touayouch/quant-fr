"""Notation des tests métier : chaque fonction rend plusieurs mesures entre 0 et 1 pour une réponse."""

from __future__ import annotations

import json
import re
import unicodedata

from quant_fr.business.cases import TOOLS

TOOL_NAMES = "|".join(t["function"]["name"] for t in TOOLS)


def normalize(text: object) -> str:
    """Minuscules, sans accents ni espaces en double."""
    ascii_text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", ascii_text.lower()).strip()


def without_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S)


def to_number(value: object) -> float | None:
    """Accepte 1234.5, « 1234,50 » et « 1 234,50 € »."""
    if isinstance(value, (int, float)):
        return float(value)
    digits = re.sub(r"[^\d,.\-]", "", str(value))
    if "," in digits:
        digits = digits.replace(".", "").replace(",", ".")
    try:
        return float(digits)
    except ValueError:
        return None


def same_value(got: object, expected: object) -> bool:
    if isinstance(expected, (int, float)):
        number = to_number(got)
        return number is not None and abs(number - expected) < 0.011
    return normalize(got or "") == normalize(expected)


def first_json(text: str, start: int = 0) -> object | None:
    """Premier objet JSON valide à partir de `start`, texte autour ignoré."""
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text[start:]):
        try:
            return decoder.raw_decode(text, start + m.start())[0]
        except json.JSONDecodeError:
            continue
    return None


def score_extraction(output: str, gold: dict) -> dict[str, float]:
    got = first_json(without_thinking(output))
    if not isinstance(got, dict):
        return {"valid_json": 0.0, "fields": 0.0, "exact": 0.0}
    correct = sum(same_value(got.get(key), value) for key, value in gold.items())
    return {"valid_json": 1.0, "fields": correct / len(gold), "exact": float(correct == len(gold))}


def score_docqa(output: str, gold: str | None) -> dict[str, float]:
    """gold = None : le document ne contient pas la réponse, et le modèle doit le dire."""
    text = normalize(without_thinking(output))
    abstained = any(s in text for s in ("absente", "ne figure pas", "n'est pas mentionn"))
    if gold is None:
        return {"correct": float(abstained), "answerable": 0.0}
    found = re.search(rf"(?<!\d){re.escape(gold)}(?!\d)", text) is not None
    return {"correct": float(found and not abstained), "answerable": 1.0}


def parse_tool_call(text: str) -> dict | None:
    """Premier appel d'outil, au format Hermes (Qwen) ou Mistral.

    Hermes  : <tool_call>{"name": ..., "arguments": {...}}</tool_call>
    Mistral : [TOOL_CALLS]nom[ARGS]{...}, ou nom{...} une fois les tokens spéciaux retirés par vLLM
    """
    text = without_thinking(text)
    mistral = re.search(rf"\b({TOOL_NAMES})\s*(?:\[ARGS\])?\s*(?=\{{)", text)
    if mistral:
        name, args = mistral.group(1), first_json(text, mistral.end())
    else:
        call = first_json(text)
        if not isinstance(call, dict) or "name" not in call:
            return None
        name, args = call["name"], call.get("arguments")
    return {"name": name, "arguments": args if isinstance(args, dict) else {}}


def to_hour(value: object) -> str | None:
    """« 14h », « 14:00 » et « 14 h 00 » donnent tous 14:00."""
    m = re.match(r"\s*(\d{1,2})\D*(\d{2})?", str(value or ""))
    return f"{int(m.group(1)):02d}:{m.group(2) or '00'}" if m else None


def score_tools(output: str, gold: dict) -> dict[str, float]:
    call = parse_tool_call(output)
    if call is None:
        return {"called": 0.0, "name": 0.0, "args": 0.0}
    name_ok = call["name"] == gold["name"]
    args = dict(call["arguments"])
    if "heure" in args:
        args["heure"] = to_hour(args["heure"])
    args_ok = all(same_value(args.get(key), value) for key, value in gold["args"].items())
    return {"called": 1.0, "name": float(name_ok), "args": float(name_ok and args_ok)}


def score_long(output: str, gold: str) -> dict[str, float]:
    return {"correct": float(gold in re.sub(r"\s", "", output))}


SCORERS = {"extraction": score_extraction, "docqa": score_docqa, "tools": score_tools, "long": score_long}
MAIN_METRIC = {"extraction": "exact", "docqa": "correct", "tools": "args", "long": "correct"}

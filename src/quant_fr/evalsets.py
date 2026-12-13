"""Jeux d'évaluation parallèles FR / EN (mêmes items dans les deux langues), jamais utilisés pour la calibration."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

LANGS = ("fr", "en")
REVISIONS = {
    "facebook/belebele": "c8e56b6fb6e58e7000e648ffb8828375ac7c059b",
    "CohereLabs/Global-MMLU-Lite": "36c2fd756f19ccf13a9a96c8e53ccecc02192b8b",
    "wmt/wmt14": "b199e406369ec1b7634206d3ded5ba45de2fe696",
    "bofenghuang/mt-bench-french": "74e82855baff0bef4569d4cf8c0b444fd1c1b2cc",
}
MT_BENCH_EN_URL = (
    "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl"
)
MC_TEMPLATE = {
    "fr": "{context}Question : {question}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\n\n"
    "Réponds uniquement par la lettre de la bonne réponse.",
    "en": "{context}Question: {question}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\n\n"
    "Answer only with the letter of the correct option.",
}


def _file(repo: str, name: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, name, repo_type="dataset", revision=REVISIONS[repo]))


def _jsonl(text: str) -> list[dict]:
    return [json.loads(line) for line in text.split("\n") if line.strip()]


def _parquet(repo: str, name: str) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(_file(repo, name)).to_pylist()


def mt_bench(lang: str) -> dict[str, str]:
    """Premier tour des 80 questions."""
    if lang == "fr":
        text = _file("bofenghuang/mt-bench-french", "question.jsonl").read_text(encoding="utf-8")
    else:
        text = urllib.request.urlopen(MT_BENCH_EN_URL, timeout=60).read().decode("utf-8")
    return {str(r["question_id"]): r["turns"][0] for r in _jsonl(text)}


def news_documents(lang: str, sentences: int = 10) -> dict[str, str]:
    """newstest2014 : blocs de phrases consécutives, alignés entre les deux langues."""
    rows = [r["translation"][lang] for r in _parquet("wmt/wmt14", "fr-en/test-00000-of-00001.parquet")]
    return {str(i): " ".join(rows[i : i + sentences]) for i in range(0, len(rows) - sentences + 1, sentences)}


def translation(n: int = 300, sentences: int = 3) -> dict[str, dict]:
    rows = [r["translation"] for r in _parquet("wmt/wmt14", "fr-en/test-00000-of-00001.parquet")]
    step = len(rows) // n
    return {
        str(i): {lang: " ".join(r[lang] for r in rows[i : i + sentences]) for lang in LANGS}
        for i in range(0, n * step, step)
    }


def multiple_choice(name: str, lang: str) -> dict[str, dict]:
    """{id: {"prompt": ..., "answer": "A".."D"}} pour belebele (compréhension) ou mmlu (connaissances)."""
    out = {}
    if name == "belebele":
        code = {"fr": "fra_Latn", "en": "eng_Latn"}[lang]
        for r in _jsonl(_file("facebook/belebele", f"data/{code}.jsonl").read_text(encoding="utf-8")):
            prompt = MC_TEMPLATE[lang].format(
                context=r["flores_passage"] + "\n\n",
                question=r["question"],
                a=r["mc_answer1"],
                b=r["mc_answer2"],
                c=r["mc_answer3"],
                d=r["mc_answer4"],
            )
            out[f"{r['link']}#{r['question_number']}"] = {
                "prompt": prompt,
                "answer": "ABCD"[int(r["correct_answer_num"]) - 1],
            }
    elif name == "mmlu":
        for r in _parquet("CohereLabs/Global-MMLU-Lite", f"{lang}/test-00000-of-00001.parquet"):
            prompt = MC_TEMPLATE[lang].format(
                context="", question=r["question"], a=r["option_a"], b=r["option_b"], c=r["option_c"], d=r["option_d"]
            )
            out[r["sample_id"]] = {"prompt": prompt, "answer": r["answer"]}
    else:
        raise KeyError(name)
    return out

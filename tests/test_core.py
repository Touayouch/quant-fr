import json

import pytest

from quant_fr.agreement import agreement
from quant_fr.calib import SHARD_DIRS, drop_shared_prefix, load_dialogues, select
from quant_fr.stats import bootstrap, merge_seeds, paired_deltas


@pytest.fixture
def root(tmp_path):
    for lang, name in SHARD_DIRS.items():
        d = tmp_path / "regen" / name
        d.mkdir(parents=True)
        rows = [
            {
                "id": f"{lang}-{i}",
                "lang": lang,
                "prompt": "p",
                "response": "r",
                "finish_reason": "length" if i == 0 else "stop",
            }
            for i in range(21)
        ]
        (d / "shard_00000.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return tmp_path


def test_truncated_answers_are_dropped(root):
    ids = {r["id"] for r in load_dialogues(root, "fr")}
    assert len(ids) == 20 and "fr-0" not in ids


def test_mix_is_balanced_and_nested(root):
    small, big = select(root, "mix", 8), select(root, "mix", 16)
    assert [r["lang"] for r in small] == ["fr", "en"] * 4
    assert big[:8] == small


def test_not_enough_data(root):
    with pytest.raises(ValueError):
        select(root, "fr", 100)


def test_agreement():
    ref = {"a": [1, 2, 3, 4], "b": [5, 6]}
    assert agreement(ref, ref) == {"n": 2, "identical": 1.0, "prefix": 1.0}
    assert agreement(ref, {"a": [1, 2, 9, 4], "b": [5, 6]}) == {"n": 2, "identical": 0.5, "prefix": 0.75}


def test_agreement_needs_same_prompts():
    with pytest.raises(ValueError):
        agreement({"a": [1]}, {"b": [1]})


def test_paired_stats():
    d = paired_deltas({"a": 1.0, "b": 2.0}, {"b": 2.5, "a": 1.5})
    assert d == {"a": 0.5, "b": 0.5}
    assert bootstrap(list(d.values())) == (0.5, 0.5, 0.5)
    mean, lo, hi = bootstrap([0.0, 1.0] * 50)
    assert mean == 0.5 and 0.35 < lo < 0.5 < hi < 0.65


def test_merge_seeds():
    runs = {
        "fp16": {"nll": {"fr": {"a": 1.0}}},
        "g_s0": {"nll": {"fr": {"a": 1.0}}, "mmlu": {"fr": {"a": 1.0}}},
        "g_s1": {"nll": {"fr": {"a": 3.0}}},
    }
    assert merge_seeds(runs) == {"fp16": {"nll": {"fr": {"a": 1.0}}}, "g": {"nll": {"fr": {"a": 2.0}}}}


def test_drop_shared_prefix():
    system = list(range(100))
    assert drop_shared_prefix([system + [1, 2], system + [3]]) == [[0, 1, 2], [0, 3]]
    short = [[7, 7, 1], [7, 7, 2]]
    assert drop_shared_prefix(short) == short

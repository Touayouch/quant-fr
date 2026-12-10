import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_tau_from_counters():
    speed = load("speed")
    before = {"vllm:spec_decode_num_drafts": 10, "vllm:spec_decode_num_accepted_tokens": 5}
    after = {"vllm:spec_decode_num_drafts": 30, "vllm:spec_decode_num_accepted_tokens": 45}
    assert speed.tau_from(before, after) == 3.0
    assert speed.tau_from({}, {}) is None


def run(tps: dict, texts: dict | None = None, drafter: str | None = None) -> dict:
    runs = {k: {"tok_per_s": v, "tau": 2.5 if drafter else None} for k, v in tps.items()}
    for k in runs:
        if k.endswith("_b1"):
            runs[k]["texts"] = texts or {"a": "x", "b": "y"}
    return {"drafter": drafter, "runs": runs}


def test_summary_gains_and_lossless_check():
    summ = load("speed_summary")
    runs = {
        "fp16": run({"fr_b1": 20.0, "en_b1": 20.0, "fr_b8": 150.0}),
        "fp16_e4b": run({"fr_b1": 50.0, "en_b1": 40.0, "fr_b8": 225.0}, drafter="d"),
        "q4": run({"fr_b1": 30.0, "en_b1": 30.0, "fr_b8": 160.0}, texts={"a": "x", "b": "z"}),
        "q4_e4b": run({"fr_b1": 60.0, "en_b1": 60.0, "fr_b8": 230.0}, texts={"a": "x", "b": "y"}, drafter="d"),
    }
    table = summ.summary(runs, "fp16")
    lines = {line.split(" | ")[0].strip("| "): line for line in table.splitlines()[2:]}
    assert "50.0 (×2.50)" in lines["fp16_e4b"]
    assert "| 100% |" in lines["fp16_e4b"]
    assert "| 50% |" in lines["q4_e4b"]  # une réponse sur deux diffère de q4 seul
    assert "×" not in lines["fp16"]
    assert table.splitlines()[0].index("fr batch 1") < table.splitlines()[0].index("en batch 1")


def test_capacity_stops_at_first_failing_level():
    cap = load("capacity")

    def lv(c, ttft, speed, err=0):
        return {"concurrency": c, "errors": err, "ttft_p95": ttft, "user_tok_s_p10": speed}

    levels = [lv(1, 0.2, 40), lv(4, 0.4, 30), lv(16, 1.5, 12), lv(32, 2.5, 9), lv(64, 1.0, 20)]
    assert cap.capacity(levels, ttft=2.0, speed=10.0) == 16
    assert cap.capacity([lv(1, 0.2, 40, err=1)], 2.0, 10.0) == 0

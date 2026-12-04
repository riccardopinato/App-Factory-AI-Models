#!/usr/bin/env python3
"""Validate actual emulator logcat evidence from a fresh isolated Android launch.

This gate only proves a CPU TFLite interpreter was invoked by an Android
emulator on synthetic tensor data; not audio accuracy or physical-device E4.
"""
import argparse
import json
import re
from pathlib import Path

SUCCESS = re.compile(
    r"TINYAI_ANDROID_INFER_OK input=(\d+) output=(\d+) model=(\d+) latencyMs=(\d+)"
)

def evaluate(log: str) -> dict:
    if "TINYAI_ANDROID_INFER_FAIL" in log:
        raise ValueError("Android inference reported failure")
    hits = SUCCESS.findall(log)
    if len(hits) != 1:
        raise ValueError(f"expected exactly one Android inference success, observed {len(hits)}")
    a, b, m, ms = (int(x) for x in hits[0])
    if not (a > 0 and b > 0 and m == 18800 and 0 <= ms < 15000):
        raise ValueError("invalid native tensors, model identity or timeout")
    return {
        "scope": "ANDROID_EMULATOR_SYNTHETIC_TFLITE_GRAPH_ONLY",
        "result": "PASS",
        "input_bytes": a,
        "output_bytes": b,
        "model_bytes": m,
        "wall_latency_ms_one_call": ms,
        "natural_speech_accuracy_tested": False,
        "physical_android_device_tested": False,
        "e4_granted": False,
        "commercial_redistribution_approved": False,
    }

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", required=True)
    p.add_argument("--report", required=True)
    args = p.parse_args()
    evidence = evaluate(Path(args.log).read_text(encoding="utf-8", errors="replace"))
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("TINYAI_EMULATOR_CPU_INFERENCE_PASS", json.dumps(evidence, sort_keys=True))

if __name__ == "__main__":
    main()

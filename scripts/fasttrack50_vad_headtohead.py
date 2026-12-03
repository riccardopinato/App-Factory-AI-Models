#!/usr/bin/env python3
"""FastTrack 5.0: exact-model Silero vs microWakeWord VAD on IDENTICAL WAV clips.

A diagnostic comparison, not equivalence of algorithms, population accuracy,
Android E4, or promotion from E2. Publisher model SHA and WAV SHA are required.
"""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.fasttrack49_wake_original_frontend import (
    SOURCE_COMMIT, WAV_BASE, WAV_SHA, fetch, pcm_from_wav,
    original_c_features, infer,
)
from scripts.silero_vad_probe import probabilities
from scripts.validate_registry import ROOT

SILERO_SHA = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
SILERO_BYTES = 2204103


def score_predictions(rows):
    """Report each decision, not a pooled accuracy from correlated gain variants."""
    if not rows:
        raise ValueError("no samples")
    errors = {"silero": [], "microwakeword": []}
    for row in rows:
        expected = row["expected_speech"]
        for key in errors:
            if row[key]["triggered"] != expected:
                errors[key].append({"clip": row["clip"], "gain": row["gain"]})
    return {"count": len(rows), "errors": errors,
            "error_counts": {key: len(value) for key, value in errors.items()}}


def run(model_path: Path):
    import numpy as np
    import onnxruntime as ort

    source = model_path.read_bytes()
    if len(source) != SILERO_BYTES or hashlib.sha256(source).hexdigest() != SILERO_SHA:
        raise ValueError("TAI-002 original publisher ONNX model mismatch")
    registry = json.loads((ROOT / "registry/MODELS.json").read_text(encoding="utf-8"))
    models = {r["id"]: r for r in registry["models"]}
    if models["TAI-002"]["evidence_level"] != "E3" or models["TAI-030"]["evidence_level"] != "E2":
        raise ValueError("unexpected evidence baseline; do not silently promote grades")
    source_asset = next(x for x in models["TAI-030"]["source_assets"] if x["path"].endswith(".tflite"))
    model_url = (f"https://raw.githubusercontent.com/esphome/micro-wake-word-models/"
                 f"{SOURCE_COMMIT}/models/v2/vad.tflite")
    micro = fetch(model_url, 200000, source_asset["sha256"])
    if len(micro) != source_asset["bytes"]:
        raise ValueError("TAI-030 original model size mismatch")

    config_asset = next(x for x in models["TAI-030"]["source_assets"] if x["path"].endswith(".json"))
    config = json.loads(fetch(model_url.replace(".tflite", ".json"), 4096, config_asset["sha256"]))
    threshold = float(config["micro"]["probability_cutoff"])
    window = int(config["micro"]["sliding_window_size"])
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    rows = []
    for clip, sha in sorted(WAV_SHA.items()):
        wav = pcm_from_wav(fetch(WAV_BASE + clip, 400000, sha))
        for gain in (1.0, 0.5, 0.25):
            adjusted = np.clip(wav.astype(np.float32) * gain, -32768, 32767).astype(np.int16)
            silero_input = adjusted.astype(np.float32) / 32768.0
            silero_probs = probabilities(session, silero_input, num_frames=100)
            silero_peak = max(silero_probs)
            micro_scores = infer(micro, original_c_features(adjusted), threshold, window)
            rows.append({"clip": clip, "wav_sha256": sha, "gain": gain,
                         "expected_speech": not clip.startswith("silence"),
                         "silero": {"peak": round(silero_peak, 6), "triggered": silero_peak >= 0.5,
                                    "frames": len(silero_probs)},
                         "microwakeword": micro_scores})
    return {
        "experiment": "FASTTRACK50_VAD_HEAD_TO_HEAD_BATCH02",
        "model_sha256": {"TAI-002": SILERO_SHA, "TAI-030": source_asset["sha256"]},
        "model_evidence": {"TAI-002": "E3", "TAI-030": "E2_HOLD"},
        "comparability": "same SHA-pinned WAV and gain; different model temporal decisions; diagnostic only",
        "source_fixture_count": len(WAV_SHA), "correlated_gain_factors": 3,
        "rows": rows, "summary": score_predictions(rows),
        "android_device_tested": False, "commercial_rights_approved": False,
        "stage_promotion_applied": False,
        "limitations": "Three 1-second TFLM fixtures; gains are correlated, not independent speakers/noise."
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silero-model", required=True, type=Path)
    parser.add_argument("--output", default="build/fasttrack50-vad-headtohead.json", type=Path)
    args = parser.parse_args()
    report = run(args.silero_model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"experiment": report["experiment"], "summary": report["summary"],
                      "no_promotion": True}, sort_keys=True))


if __name__ == "__main__":
    main()

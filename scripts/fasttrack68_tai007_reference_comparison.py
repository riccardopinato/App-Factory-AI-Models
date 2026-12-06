#!/usr/bin/env python3
"""TAI-007 vs TAI-034: same pinned real audio, original source DSP, no tuning.

Quantized third-party INT8 mel-patch graph vs official Google MediaPipe YAMNet
waveform classifier. Diagnostic only: different tensor inputs and runtimes.
Do not treat reference E3 as evidence that community INT8 is valid.
"""
import csv
import hashlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from tflite_runtime.interpreter import Interpreter

from scripts.fasttrack67_yamnet_exact_google_frontend import (
    GOOGLE_COMMIT, ORIGINAL, infer, original_mel, original_python,
)
from scripts.fasttrack49_wake_original_frontend import WAV_BASE, WAV_SHA, fetch, pcm_from_wav
from scripts.fasttrack61_yamnet_int8_original import REPO, exact_original_audio
from scripts.yamnet_real_audio_probe import (
    MODEL_SHA as REFERENCE_SHA, MODEL_URL as REFERENCE_URL, exact_download, collect,
)

INT8_REVISION = "43178fa4e1adb03a3a108bf5453061e89f8de89c"
INT8_SHA256 = "d6f508a6a5cb9926f3e5d6fb20d21e2127c3d9eff42c37cf8e8b4c1f5c2b1948"
CLASS_MAP_SHA256 = "cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2"
MAX_PACK_EXCLUSIVE = 10_000_000


def verify(blob, sha, name):
    if hashlib.sha256(blob).hexdigest() != sha:
        raise ValueError(f"{name} publisher checkpoint changed")
    return blob


def extract_cat(scores):
    return max((float(v) for name, v in scores if name.strip().casefold() == "cat"), default=0.0)


def quality(positive, negatives):
    """Fixed diagnostic threshold from the earlier experiment, not optimised."""
    gap = positive["cat_score"] - max(x["cat_score"] for x in negatives)
    passed = positive["cat_score"] >= 0.20 and positive["cat_rank"] <= 5 and gap >= 0.10
    return {"cat_margin": round(float(gap), 6), "fixed_gate_pass": bool(passed)}


def main():
    import mediapipe as mp
    from scripts.fasttrack67_yamnet_exact_google_frontend import tf

    weights = verify(Path(hf_hub_download(REPO, "yamnet.tflite", revision=INT8_REVISION)).read_bytes(),
                     INT8_SHA256, "community INT8")
    classes = verify(Path(hf_hub_download(REPO, "yamnet_class_map.csv", revision=INT8_REVISION)).read_bytes(),
                     CLASS_MAP_SHA256, "YAMNet 521 class map")
    if len(weights) + len(classes) >= MAX_PACK_EXCLUSIVE:
        raise ValueError("INT8 model and mandatory labels exceed 10MB")
    labels = [r["display_name"] for r in csv.DictReader(io.StringIO(classes.decode("utf-8-sig")))]
    cat_index = next((i for i, name in enumerate(labels) if name.casefold().strip() == "cat"), None)
    if len(labels) != 521 or cat_index is None:
        raise ValueError("unexpected published 521 class mapping")
    reference = exact_download(REFERENCE_URL, 9_000_000, REFERENCE_SHA)[0]
    cat, _ = exact_original_audio()
    samples = [("cat", cat), ("silence", np.zeros_like(cat))]
    for wavname in ("yes_1000ms.wav", "no_1000ms.wav"):
        raw = fetch(WAV_BASE + wavname, 400000, WAV_SHA[wavname])
        samples.append((wavname, pcm_from_wav(raw).astype(np.float32) / 32768.0))

    integer = Interpreter(model_content=weights, num_threads=2)
    integer.allocate_tensors()
    inp = integer.get_input_details()[0]
    out = integer.get_output_details()[0]
    if inp["dtype"] not in (np.int8, np.uint8) or out["dtype"] not in (np.int8, np.uint8):
        raise ValueError("community YAMNet is not INT8 input+output")
    input_scale, input_zero = inp["quantization"]
    if input_scale <= 0 or out["quantization"][0] <= 0:
        raise ValueError("invalid input/output INT8 quantization")

    AudioData = mp.tasks.components.containers.AudioData
    options = mp.tasks.audio.AudioClassifierOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=reference),
        running_mode=mp.tasks.audio.RunningMode.AUDIO_CLIPS,
        max_results=521,
    )
    observations = []
    with tempfile.TemporaryDirectory() as td:
        features, params = original_python(Path(td))
        with mp.tasks.audio.AudioClassifier.create_from_options(options) as classifier:
            for name, wave in samples:
                patch = original_mel(wave, features, params)
                quantized = infer(integer, patch, cat_index, labels)
                audio = AudioData.create_from_array(wave.astype(np.float32), sample_rate=16000)
                float_results = collect(classifier.classify(audio))
                if not float_results:
                    raise ValueError("official reference produced no categories")
                quant = np.rint(patch / input_scale + input_zero)
                bounds = (-128, 127) if inp["dtype"] == np.int8 else (0, 255)
                saturated = np.mean((quant < bounds[0]) | (quant > bounds[1]))
                observations.append({
                    "label": name,
                    "mel_sha256": hashlib.sha256(np.asarray(patch, dtype="<f4").tobytes()).hexdigest(),
                    "int8": quantized,
                    "reference_float_cat_max": round(extract_cat(float_results), 6),
                    "int8_input_saturation_ratio": round(float(saturated), 6),
                    "mel_range": [round(float(patch.min()), 6), round(float(patch.max()), 6)],
                })
    qdiag = quality(observations[0]["int8"], [x["int8"] for x in observations[1:]])
    ref_gap = round(observations[0]["reference_float_cat_max"]
                    - max(x["reference_float_cat_max"] for x in observations[1:]), 6)
    report = {
        "id": "TAI-007", "comparison_reference": "TAI-034",
        "original_google_frontend_commit": GOOGLE_COMMIT,
        "original_google_frontend_git_blobs": ORIGINAL,
        "community_revision": INT8_REVISION, "community_model_sha256": INT8_SHA256,
        "community_class_map_sha256": CLASS_MAP_SHA256,
        "community_pack_bytes": len(weights) + len(classes),
        "reference_model_sha256": REFERENCE_SHA,
        "inputs": observations,
        "original_fixed_int8_quality_gate": qdiag,
        "reference_cat_margin_on_same_audio": ref_gap,
        "diagnostic_pass": bool(qdiag["fixed_gate_pass"]),
        "evidence_level_unchanged": "E0", "promotion_applied": False,
        "original_real_audio_samples": 3, "synthetic_silence_samples": 1,
        "android_tested": False, "commercial_rights_approved": False,
        "limits": "INT8 community 96x64 mel-patch classifier vs official float32 waveform Tasks classifier. Same WAV, different input contract; cat/silence/yes/no not representative accuracy. No change of threshold or class index allowed.",
    }
    output = Path("build/fasttrack68/tai007/float_vs_int8.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("TAI007_INT8_DIAGNOSTIC", json.dumps({
        "int8_gate": qdiag, "reference_cat_margin": ref_gap,
        "reference_sha256": REFERENCE_SHA, "int8_sha256": INT8_SHA256,
        "input_saturation": [x["int8_input_saturation_ratio"] for x in observations],
        "observations": observations,
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

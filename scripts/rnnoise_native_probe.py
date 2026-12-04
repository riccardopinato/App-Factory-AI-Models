#!/usr/bin/env python3
"""Real original RNNoise 48k PCM inference (TAI-038), diagnostic NOT E3.

The exact publisher build and cryptographic model download happen in CI.
This script tests the compiled native example on original deterministically
constructed, held-out PCM inputs. It does NOT prove independent speech quality,
native Android behavior, or a commercially redistributable complete pack.
"""
import argparse
import array
import hashlib
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE_SHA = "70f1d256acd4b34a572f999a05c87bf00b67730d"
MODEL_ARCHIVE_SHA = "0a8755f8e2d834eff6a54714ecc7d75f9932e845df35f8b59bc52a7cfe6e8b37"
FRAME_SIZE = 480
SAMPLE_RATE = 48000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pcm(duration_frames=220, mode="mixed"):
    """Synthetic reproducible probes, not a proxy for human-speech accuracy."""
    rng = random.Random(38039)
    samples = array.array("h")
    for n in range(duration_frames * FRAME_SIZE):
        t = n / SAMPLE_RATE
        noise = rng.gauss(0, 0.06)
        clean = (0.32 * math.sin(2 * math.pi * 211 * t) +
                 0.12 * math.sin(2 * math.pi * 423 * t)) if mode == "mixed" else 0
        value = max(-0.999, min(0.999, clean + noise))
        samples.append(round(32767 * value))
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def stats(pcm_bytes):
    a = array.array("h")
    a.frombytes(pcm_bytes)
    if sys.byteorder != "little":
        a.byteswap()
    return {"rms": (sum(x*x for x in a) / len(a)) ** 0.5,
            "peak": max(abs(x) for x in a), "samples": len(a)}


def run(build_dir, output):
    repo = build_dir.resolve()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if commit != SOURCE_SHA:
        raise ValueError(f"source mismatch: {commit}")
    version = (repo / "model_version").read_text().strip()
    if version != MODEL_ARCHIVE_SHA:
        raise ValueError(f"weights expected SHA mismatch: {version}")
    archive = repo / f"rnnoise_data-{version}.tar.gz"
    if not archive.is_file() or sha(archive) != version:
        raise ValueError("publisher model archive absent or SHA-256 mismatch")
    demo = repo / "examples" / "rnnoise_demo"
    if not demo.is_file():
        raise ValueError("original native RNNoise executable missing")
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for mode in ("mixed", "noise_only"):
            src = root / (mode + "-in.sw")
            dst = root / (mode + "-out.sw")
            raw = pcm(mode=mode)
            src.write_bytes(raw)
            subprocess.run([str(demo), str(src), str(dst)],
                           cwd=repo, check=True, timeout=50)
            enhanced = dst.read_bytes()
            # Official examples/rnnoise_demo.c discards the first 480-sample\n            # frame (warm-up), then writes exactly N-1 frames.\n            expected_bytes = len(raw) - FRAME_SIZE * 2\n            if len(enhanced) != expected_bytes or len(enhanced) % (FRAME_SIZE*2):\n                raise ValueError(f"{mode}: wrong output length {len(enhanced)}, expected {expected_bytes}")
            if enhanced == raw[FRAME_SIZE*2:]:
                raise ValueError(f"{mode}: passthrough instead of denoising")
            a, b = stats(raw), stats(enhanced)
            # Complete suppression is a valid result on noise-only input.
            results[mode] = {
                "input_sha256": hashlib.sha256(raw).hexdigest(),
                "output_sha256": hashlib.sha256(enhanced).hexdigest(),
                "input_rms_pcm16": round(a["rms"], 4),
                "output_rms_pcm16": round(b["rms"], 4),
                "input_peak": a["peak"], "output_peak": b["peak"],
                "samples": a["samples"]
            }
    blob = repo / "weights_blob.bin"
    if not blob.is_file():
        raise ValueError("loadable original model weights_blob.bin not produced")
    size = blob.stat().st_size
    if not (0 < size < 10_000_000):
        raise ValueError(f"weights blob violates 10MB model-size gate: {size}")
    report = {
        "model_id": "TAI-038", "source_commit": SOURCE_SHA,
        "official_archive_sha256": MODEL_ARCHIVE_SHA,
        "weights_blob_sha256": sha(blob), "weights_blob_bytes": size,
        "runtime": "Original Xiph rnnoise_demo, Linux native CPU 48k PCM16 mono",
        "diagnostics": results,
        "actual_inference": True,
        "independent_real_speech_quality_proven": False,
        "complete_pack_under_10mb_proven": False,
        "evidence_level_promoted": False,
        "status": "NATIVE_INFERENCE_DIAGNOSTIC_PASS_NO_E3",
        "limitations": "Synthetic waveforms, not independent human speech; model weights alone do not measure all necessary runtime assets or guarantee speech enhancement"
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.build_dir, args.output)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Publisher-pinned RNNoise native quality vs independent Google real voice clips.

This is a genuine clean-reference evaluation, not the synthetic functional
smoke test. The model was not trained in this repository. Only an exact-head
GitHub Actions success can be recorded as evidence.
"""
import argparse
import hashlib
import io
import json
import random
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

GOOGLE_URL = "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"
GOOGLE_SHA = "49650f2341b26d886b46b3f4fb8fed59e30300b17550f1ee4a768b3106cf93a0"
PUBLISHER_SHA = "70f1d256acd4b34a572f999a05c87bf00b67730d"
MODEL_ARCHIVE_SHA = "0a8755f8e2d834eff6a54714ecc7d75f9932e845df35f8b59bc52a7cfe6e8b37"
FRAME = 480
SR = 48000


def source_clips():
    request = urllib.request.Request(GOOGLE_URL, headers={"User-Agent": "AppFactory-TinyAI-E3-Voice/1"})
    with urllib.request.urlopen(request, timeout=180) as handle:
        payload = handle.read(420_000_001)
    if len(payload) > 420_000_000 or hashlib.sha256(payload).hexdigest() != GOOGLE_SHA:
        raise ValueError("Google original speech publisher archive SHA256 mismatch/oversized")
    selected = []
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        filenames = sorted(
            n for n in archive.namelist()
            if n.lower().endswith(".wav")
            and any("/" + label + "/" in "/" + n for label in ("go", "stop"))
            and not Path(n).name.startswith("._")
            and "__MACOSX" not in n
        )
        speakers = set()
        for filename in filenames:
            if filename.startswith("/") or ".." in Path(filename).parts:
                raise ValueError("unsafe archive entry")
            speaker = Path(filename).stem.split("_nohash_")[0]
            if speaker in speakers:
                continue
            original = archive.read(filename)
            rate, wav = wavfile.read(io.BytesIO(original))
            if rate != 16000 or wav.dtype != np.int16 or wav.ndim != 1 or len(wav) < 12000:
                continue
            # 16 -> 48 kHz, exactly original recorded speech plus resampling.
            clean = resample_poly(wav.astype(np.float64) / 32768.0, 3, 1)
            clean = np.pad(clean[:SR], (0, max(0, SR - len(clean))))
            selected.append((filename, speaker, hashlib.sha256(original).hexdigest(), clean))
            speakers.add(speaker)
            if len(selected) == 8:
                break
    if len(selected) != 8 or len({x[1] for x in selected}) != 8:
        raise ValueError("8 distinct actual original recorded speakers required")
    return selected, len(payload)


def si_sdr_db(estimate, truth):
    # Both vectors are already frame-aligned, with optional DSP latency
    # compensated below by a predeclared +/- 15 ms cross-correlation.
    truth = truth - np.mean(truth)
    estimate = estimate - np.mean(estimate)
    signal_energy = float(np.dot(truth, truth))
    if signal_energy < 1e-10:
        raise ValueError("silent official speech fixture")
    projection = np.dot(estimate, truth) / signal_energy * truth
    noise = estimate - projection
    return 10 * np.log10((float(np.dot(projection, projection)) + 1e-12) /
                         (float(np.dot(noise, noise)) + 1e-12))


def match_latency(out, reference):
    # Original example discards first 480 input samples; any additional DSP
    # look-ahead is compensated by correlation with CLEAN voice only.
    from scipy.signal import correlate, correlation_lags
    max_lag = 720  # 15 ms at 48kHz, fixed BEFORE quality evaluation
    corr = correlate(out, reference, mode="full", method="fft")
    lags = correlation_lags(len(out), len(reference), mode="full")
    valid = np.abs(lags) <= max_lag
    lag = int(lags[valid][int(np.argmax(corr[valid]))])
    if lag >= 0:
        return out[lag:], reference[:len(out)-lag], lag
    return out[:len(out)+lag], reference[-lag:], lag


def run(build_dir, destination):
    from scripts.rnnoise_native_probe import SOURCE_SHA, MODEL_ARCHIVE_SHA as EXPECTED_MODEL, sha
    if SOURCE_SHA != PUBLISHER_SHA or EXPECTED_MODEL != MODEL_ARCHIVE_SHA:
        raise ValueError("publisher pinned SHA discrepancy")
    repo = build_dir.resolve()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if commit != PUBLISHER_SHA:
        raise ValueError(f"unapproved rnnoise source revision {commit}")
    archive = repo / f"rnnoise_data-{MODEL_ARCHIVE_SHA}.tar.gz"
    if not archive.is_file() or sha(archive) != MODEL_ARCHIVE_SHA:
        raise ValueError("rnnoise publisher weights archive not verified")
    demo = repo / "examples/rnnoise_demo"
    if not demo.is_file():
        raise ValueError("native original denoiser missing")
    blob = repo / "weights_blob.bin"
    if not blob.is_file() or blob.stat().st_size < 1:
        raise ValueError("no original loadable weights blob")
    # Count the actual x86_64 Linux runtime + embedded trained original model.
    # The demo links Xiph's generated model into librnnoise; blob is a
    # separately exported reproducibility proof, conservatively counted too.
    lib=repo / ".libs/librnnoise.so"
    binary=repo / "examples/.libs/rnnoise_demo"
    if not lib.is_file() or not binary.is_file():
        raise ValueError("the complete original native dynamic runtime is missing")
    assets=[
      {"path":"weights_blob.bin","bytes":blob.stat().st_size,"sha256":sha(blob)},
      {"path":".libs/librnnoise.so","bytes":lib.stat().st_size,"sha256":sha(lib)},
      {"path":"examples/.libs/rnnoise_demo","bytes":binary.stat().st_size,"sha256":sha(binary)}
    ]
    complete_bytes=sum(a["bytes"] for a in assets)
    if not 0<complete_bytes<10_000_000:
        raise ValueError(f"complete source model+Linux runtime pack violates 10MB cap: {complete_bytes}")
    # Reproducible inventory SHA, not fake concatenated model-asset SHA.
    pack_manifest_sha=hashlib.sha256(json.dumps(assets,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    clips, dataset_bytes = source_clips()
    dest = destination.parent
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for i, (name, speaker, digest, clean) in enumerate(clips):
            # Two reproducible independent noise conditions per recorded clip.
            for noise_style in ("white", "low_frequency"):
                rng = np.random.default_rng(20261204 + i*2 + (noise_style == "low_frequency"))
                white = rng.normal(0.0, .065, len(clean))
                if noise_style == "white":
                    noise = white
                else:
                    # Colored noise with a strong correlated low-frequency component.
                    noise = np.convolve(white, np.ones(8)/8, mode="same") * 2.3
                noisy = np.clip(clean + noise, -.95, .95)
                ints = (noisy * 32767).astype("<i2")
                src = directory / "in.sw"
                dst = directory / "out.sw"
                src.write_bytes(ints.tobytes())
                subprocess.run([str(demo), str(src), str(dst)], cwd=repo,
                               check=True, timeout=30, stdout=subprocess.DEVNULL)
                raw = dst.read_bytes()
                if len(raw) != (len(noisy) - FRAME)*2:
                    raise ValueError(f"unexpected raw output frame length: {len(raw)}")
                enhanced = np.frombuffer(raw, dtype="<i2").astype(np.float64)/32768.0
                expected_clean = clean[FRAME:]
                aligned_enhanced, aligned_clean, lag = match_latency(enhanced, expected_clean)
                # Compare input mixture using IDENTICAL common output alignment.
                base = noisy[FRAME:]
                if lag >= 0:
                    aligned_base = base[lag:]
                else:
                    aligned_base = base[:len(base)+lag]
                before = si_sdr_db(aligned_base, aligned_clean)
                after = si_sdr_db(aligned_enhanced, aligned_clean)
                records.append({
                    "file": name, "speaker": speaker, "original_wav_sha256": digest,
                    "noise": noise_style, "alignment_lag_samples": lag,
                    "baseline_si_sdr_db": round(float(before),4),
                    "rnnoise_si_sdr_db": round(float(after),4),
                    "si_sdr_delta_db": round(float(after-before),4),
                    "output_sha256": hashlib.sha256(raw).hexdigest()
                })
    deltas = [r["si_sdr_delta_db"] for r in records]
    # Predeclared strict quality criterion across multiple real utterances.
    gate = len(records)==16 and sum(d>0 for d in deltas)>=12 and float(np.median(deltas))>=0.5
    output = {
        "model_id": "TAI-038", "publisher_revision": PUBLISHER_SHA,
        "rnnoise_model_archive_sha256": MODEL_ARCHIVE_SHA,
        "weights_blob_bytes": blob.stat().st_size,
        "weights_blob_sha256": sha(blob),
        "exact_linux_pack_assets": assets,
        "complete_linux_pack_bytes": complete_bytes,
        "complete_linux_pack_manifest_sha256": pack_manifest_sha,
        "google_source_archive_sha256": GOOGLE_SHA,
        "google_source_archive_bytes": dataset_bytes,
        "distinct_real_speakers": 8, "samples": len(records),
        "positive_si_sdr_delta": sum(d>0 for d in deltas),
        "median_si_sdr_delta_db": round(float(np.median(deltas)),4),
        "min_si_sdr_delta_db": min(deltas),
        "quality_gate_pass": bool(gate),
        "speech_tested": True,
        "pack_model_and_runtime_verified_under_10mb": True,
        "ready_to_promote_E3": False,
        "limitations": "Linux native test 16 utterance/noise pairs; not Android, natural environmental noise, general speech or approved commercial use",
        "records": records
    }
    destination.write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:output[k] for k in (
       "model_id","distinct_real_speakers","samples","median_si_sdr_delta_db",
       "positive_si_sdr_delta","quality_gate_pass","weights_blob_bytes",
       "weights_blob_sha256","complete_linux_pack_bytes","complete_linux_pack_manifest_sha256")},sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.build_dir, args.output)


if __name__ == "__main__":
    main()

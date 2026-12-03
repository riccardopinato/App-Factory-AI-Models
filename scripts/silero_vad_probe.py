#!/usr/bin/env python3
"""Real pinned-source ONNX CPU VAD test on upstream audio and one-second silence.
Not an Android, multilingual, clinical or production accuracy certification.
"""
import argparse
import hashlib
import json
import urllib.request
import wave
from pathlib import Path

REPO = "snakers4/silero-vad"
COMMIT = "446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4"
WAV_SOURCE = "tests/data/test.wav"
WAV_SIZE = 1920044
WAV_BLOB = "0b1b64ecd9b316445e06cfd5b6b709b0e5fcf18f"


def git_blob_hash(data: bytes):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\x00" + data).hexdigest()


def upstream_wav():
    url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{WAV_SOURCE}"
    with urllib.request.urlopen(url, timeout=30) as f:
        data = f.read(WAV_SIZE + 1)
    if len(data) != WAV_SIZE or git_blob_hash(data) != WAV_BLOB:
        raise ValueError("untrusted sample WAV bytes")
    return data


def prepare_audio(raw_wav: bytes):
    import io
    import numpy as np
    with wave.open(io.BytesIO(raw_wav), "rb") as f:
        if f.getnchannels() != 1 or f.getsampwidth() != 2 or f.getframerate() != 16000:
            raise ValueError("unexpected upstream audio format")
        payload = f.readframes(f.getnframes())
    return np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0


def probabilities(session, wav, num_frames=800):
    import numpy as np
    metadata = {p.name: p for p in session.get_inputs()}
    if not {"input", "state", "sr"} <= set(metadata):
        raise ValueError("ONNX input contract changed: " + str(list(metadata)))
    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros((1, 64), dtype=np.float32)
    probs = []
    max_chunks = min(len(wav) // 512, num_frames)
    for i in range(max_chunks):
        block = wav[i*512:(i+1)*512].reshape(1, 512)
        feature = np.concatenate((context, block), axis=1).astype(np.float32)
        outs = session.run(None, {"input": feature, "state": state,
                                  "sr": np.array(16000, dtype=np.int64)})
        if len(outs) < 2:
            raise ValueError("missing recurrent state in ONNX output")
        pred, state = outs[:2]
        score = float(np.asarray(pred).reshape(-1)[0])
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("invalid VAD probability")
        probs.append(score)
        context = feature[:, -64:]
    if not probs:
        raise ValueError("no audio frames")
    return probs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--expected-sha256", help="pin measured model digest in later CI run")
    parser.add_argument("--observe-unpinned", action="store_true")
    args = parser.parse_args()
    if not args.expected_sha256 and not args.observe_unpinned:
        parser.error("pinned digest or explicit discovery required")
    model = Path(args.model)
    data = model.read_bytes()
    if len(data) != 2204103:
        raise ValueError("model size differs from Git tree")
    digest = hashlib.sha256(data).hexdigest()
    if args.expected_sha256 and digest != args.expected_sha256:
        raise ValueError("Silero ONNX digest mismatch")
    import onnxruntime as ort
    import numpy as np
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    speech = prepare_audio(upstream_wav())
    probabilities_speech = probabilities(session, speech)
    probabilities_silence = probabilities(session, np.zeros(16000, dtype=np.float32))
    peak_speech = max(probabilities_speech)
    peak_silence = max(probabilities_silence)
    # This is a fixed upstream audio fixture, not a representative benchmark.
    if peak_speech <= 0.5 or peak_silence >= 0.5:
        raise ValueError(f"VAD speech/silence fixture failed {peak_speech=} {peak_silence=}")
    print(json.dumps({
        "result": "SOURCE_DISCOVERY_REAL_ONNX_INFERENCE" if args.observe_unpinned else "PINNED_SILERO_ONNX_INFERENCE_PASS",
        "model_id": "TAI-002", "bytes": len(data), "sha256": digest,
        "upstream_commit": COMMIT, "test_wav_sha256": hashlib.sha256(upstream_wav()).hexdigest(),
        "speech_peak": round(peak_speech, 5), "silence_peak": round(peak_silence, 5),
        "sample_frames": len(probabilities_speech), "tested_platform": "Linux Python ONNXRuntime CPU",
        "android_tested": False, "model_redistributed": False
    }, sort_keys=True))


if __name__ == "__main__":
    main()

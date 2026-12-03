#!/usr/bin/env python3
"""Real Google YAMNet TAI-034 audio regression. Not Android/device/rights evidence."""
import hashlib
import io
import json
import tempfile
import urllib.request
from pathlib import Path

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/latest/yamnet.tflite"
MODEL_SHA = "4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf"
SAMPLE_URL = "https://storage.googleapis.com/audioset/miaow_16k.wav"
# Discovery run records fixture SHA. Lock it to an exact 64-char digest before E3 admission.
SAMPLE_SHA = "f2a00c3a3e7596f1541c4cbd59d6034a674b76ae9c53c8784882345c044da558"

def exact_download(url, limit, required_sha):
    if url not in (MODEL_URL, SAMPLE_URL):
        raise ValueError("unapproved download")
    req = urllib.request.Request(url, headers={"User-Agent": "AppFactoryTinyAI-Lab/1.0"})
    with urllib.request.urlopen(req, timeout=50) as stream:
        if stream.geturl() != url:
            raise ValueError("unexpected URL redirect")
        payload = stream.read(limit + 1)
    if not payload or len(payload) > limit:
        raise ValueError("missing or oversized test asset")
    digest = hashlib.sha256(payload).hexdigest()
    if required_sha and digest != required_sha:
        raise ValueError("source SHA-256 mismatch; fail closed")
    return payload, digest

def collect(results):
    records = []
    for window in results:
        for classification in window.classifications:
            for c in classification.categories:
                records.append((str(c.category_name or ""), float(c.score)))
    return records

def run():
    import mediapipe as mp
    import numpy as np
    from scipy.io import wavfile

    model, model_sha = exact_download(MODEL_URL, 9_000_000, MODEL_SHA)
    sample, sample_sha = exact_download(SAMPLE_URL, 2_000_000, SAMPLE_SHA)
    sample_rate, pcm = wavfile.read(io.BytesIO(sample))
    if sample_rate != 16000 or pcm.ndim != 1 or pcm.dtype != np.int16:
        raise ValueError(f"unexpected audio fixture format: {sample_rate} {pcm.shape} {pcm.dtype}")
    positive = pcm.astype(np.float32) / 32768.0
    negative = np.zeros_like(positive, dtype=np.float32)
    AudioData = mp.tasks.components.containers.AudioData
    options = mp.tasks.audio.AudioClassifierOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
        running_mode=mp.tasks.audio.RunningMode.AUDIO_CLIPS,
        max_results=30,
    )
    with mp.tasks.audio.AudioClassifier.create_from_options(options) as classifier:
        yes = collect(classifier.classify(AudioData.create_from_array(positive, sample_rate=16000)))
        no = collect(classifier.classify(AudioData.create_from_array(negative, sample_rate=16000)))
    if not yes or not no:
        raise AssertionError("no predicted categories")
    animal = lambda a: max((score for name, score in a if any(s in name.casefold() for s in ("cat", "meow", "animal"))), default=0.0)
    cat_score = lambda a: max((score for name, score in a if name.casefold() == "cat"), default=0.0)
    positive_score = animal(yes)
    negative_score = animal(no)
    positive_cat_score = cat_score(yes)
    negative_cat_score = cat_score(no)
    report = {
        "model_id": "TAI-034", "model_sha256": model_sha,
        "audio_source_url": SAMPLE_URL, "audio_bytes": len(sample), "audio_sha256": sample_sha,
        "positive_frames_categories": len(yes), "negative_frames_categories": len(no),
        "positive_top": sorted(yes, key=lambda x:x[1], reverse=True)[:12],
        "negative_top": sorted(no, key=lambda x:x[1], reverse=True)[:8],
        "animal_score_positive_max": positive_score, "animal_score_silence_max": negative_score,
        "cat_score_positive_max": positive_cat_score, "cat_score_silence_max": negative_cat_score,
        "platform": "Linux Python MediaPipe Tasks CPU 0.10.21", "mobile_tested": False,
        "license_cleared": False, "discovery_fixture_sha_not_yet_locked": SAMPLE_SHA is None,
    }
    print(json.dumps(report, sort_keys=True), flush=True)
    if positive_score <= negative_score + 0.02 or positive_score < 0.10:
        raise AssertionError("cat/animal sample did not beat silence: no E3")
    if positive_cat_score < 0.50 or positive_cat_score <= negative_cat_score + 0.20:
        raise AssertionError("real cat category not sufficiently differentiated from silence")
    if SAMPLE_SHA is None:
        print("DISCOVERY_ONLY_POSITIVE_AUDIO_PASS; PIN_FIXTURE_SHA_BEFORE_E3", flush=True)
    else:
        print("YAMNET_REAL_CAT_AUDIO_SOURCE_PINNED_FUNCTIONAL_PASS", flush=True)

if __name__ == "__main__":
    run()

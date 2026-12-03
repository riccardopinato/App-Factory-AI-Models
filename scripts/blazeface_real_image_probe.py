#!/usr/bin/env python3
"""Real Google BlazeFace TAI-035 portrait/blank regression, scoped Linux Tasks only."""
import hashlib
import io
import json
import urllib.request

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
MODEL_SHA = "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"
PORTRAIT_URL = "https://storage.googleapis.com/mediapipe-assets/portrait.jpg"
# Discovery fetch records portrait SHA; lock it before E3.
PORTRAIT_SHA = "a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e"

def fetch(url, limit, expected_sha):
    if url not in (MODEL_URL, PORTRAIT_URL):
        raise ValueError("unapproved remote test asset")
    request = urllib.request.Request(url, headers={"User-Agent":"AppFactoryTinyAI-Lab/1.0"})
    with urllib.request.urlopen(request, timeout=50) as stream:
        if stream.geturl() != url:
            raise ValueError("unexpected redirected test asset")
        content = stream.read(limit + 1)
    if not content or len(content) > limit:
        raise ValueError("unexpected source asset size")
    sha = hashlib.sha256(content).hexdigest()
    if expected_sha and sha != expected_sha:
        raise ValueError("pinned source hash mismatch")
    return content, sha

def run():
    import mediapipe as mp
    import numpy as np
    from PIL import Image

    model, model_sha = fetch(MODEL_URL, 1_000_000, MODEL_SHA)
    portrait, image_sha = fetch(PORTRAIT_URL, 3_000_000, PORTRAIT_SHA)
    raw = np.asarray(Image.open(io.BytesIO(portrait)).convert("RGB"), dtype=np.uint8)
    if not 128 <= raw.shape[0] <= 2500 or not 128 <= raw.shape[1] <= 2500:
        raise AssertionError("unexpected portrait geometry")
    positive = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(raw))
    blank = mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=np.full((256,256,3),255,dtype=np.uint8))
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        min_detection_confidence=0.5,
    )
    with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:
        yes = detector.detect(positive)
        no = detector.detect(blank)
    faces = len(yes.detections)
    absent = len(no.detections)
    report = {
        "model_id":"TAI-035","model_sha256":model_sha,
        "portrait_source_url":PORTRAIT_URL,"portrait_bytes":len(portrait),"portrait_sha256":image_sha,
        "portrait_dimensions":list(raw.shape),"positive_faces":faces,"blank_faces":absent,
        "platform":"Linux Python MediaPipe Tasks CPU 0.10.21", "mobile_tested":False,
        "license_cleared":False,"discovery_fixture_sha_not_yet_locked":PORTRAIT_SHA is None
    }
    print(json.dumps(report,sort_keys=True),flush=True)
    if faces < 1 or absent != 0:
        raise AssertionError("real face/blank regression failed; no E3")
    if PORTRAIT_SHA is None:
        print("DISCOVERY_ONLY_FACE_REGRESSION_PASS; PIN_FIXTURE_SHA_BEFORE_E3",flush=True)
    else:
        print("BLAZEFACE_REAL_FACE_PINNED_FUNCTIONAL_PASS",flush=True)

if __name__ == "__main__":
    run()

#!/usr/bin/env python3
"""FastTrack 5.0 — original Pose Landmarker Lite at pinned SHA on exposure/mirror changes."""
import hashlib
import io
import json
from pathlib import Path
from scripts.fasttrack50_real_campaigns import (
    fetch, POSE_URL, POSE_SHA, POSE_BYTES, PERSON_URL, PERSON_SHA, PORTRAIT_URL, PORTRAIT_SHA,
)


def score(rows):
    positives = [x for x in rows if x["kind"] == "person"]
    negatives = [x for x in rows if x["kind"] == "blank"]
    return {"person_conditions": len(positives),
            "person_detected": sum(x["pose_count"] > 0 for x in positives),
            "blank_conditions": len(negatives),
            "blank_correct": sum(x["pose_count"] == 0 for x in negatives)}


def run():
    import mediapipe as mp
    import numpy as np
    from PIL import Image, ImageOps
    payload = fetch(POSE_URL, 7_000_000)
    if len(payload) != POSE_BYTES or hashlib.sha256(payload).hexdigest() != POSE_SHA:
        raise ValueError("untrusted original MediaPipe Pose Lite")
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=payload),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=2,
    )
    rows = []
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as model:
        for label, url, sha in (("person", PERSON_URL, PERSON_SHA), ("portrait", PORTRAIT_URL, PORTRAIT_SHA)):
            raw = fetch(url, 5_000_000)
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError("original photo hash mismatch")
            original = Image.open(io.BytesIO(raw)).convert("RGB")
            for mirror in (False, True):
                frame = ImageOps.mirror(original) if mirror else original
                source = np.asarray(frame, dtype=np.uint8)
                for exposure in (0.65, 1.0, 1.35):
                    pixels = np.ascontiguousarray(
                        np.clip(source.astype(np.float32) * exposure, 0, 255).astype(np.uint8))
                    result = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels))
                    count = len(result.pose_landmarks)
                    rows.append({"kind": "person", "source": label, "source_sha256": sha,
                                 "mirror": mirror, "exposure_factor": exposure,
                                 "pose_count": count,
                                 "landmark_counts": [len(x) for x in result.pose_landmarks]})
        for brightness in (0, 128, 255):
            blank = np.full((384, 384, 3), brightness, dtype=np.uint8)
            result = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=blank))
            rows.append({"kind": "blank", "brightness": brightness,
                         "pose_count": len(result.pose_landmarks)})
    for row in rows:
        if any(c != 33 for c in row.get("landmark_counts", [])):
            raise ValueError("original 33-landmark output schema mismatch")
    return {"experiment": "FASTTRACK50_VISION_POSE_BATCH03", "model_id": "TAI-048",
            "model_sha256": POSE_SHA, "model_bytes": POSE_BYTES,
            "rows": rows, "summary": score(rows), "evidence_level_unchanged": "E3",
            "android_tested": False, "commercial_release_approved": False,
            "limits": "Two photographs and deterministic appearance variants, correlated, no ground-truth pose annotations"}


def main():
    report = run()
    output = Path("build/fasttrack50-batch03-vision.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"experiment": report["experiment"], "summary": report["summary"],
                      "candidate_promotion": False}, sort_keys=True))


if __name__ == "__main__":
    main()

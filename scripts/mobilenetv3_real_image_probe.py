#!/usr/bin/env python3
"""Source-locked, tiny E3 candidate: actual Google MediaPipe image embeddings.

This is a fixed-fixture image retrieval regression, NOT broad ImageNet or
Art Drift quality, Android inference, or distribution-license clearance.
Original real imagery stays at official publisher URLs and is SHA-verified.
"""
import hashlib
import io
import json
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from scripts.validate_registry import ROOT, MAX_BYTES

MODEL_ID = "TAI-036"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/image_embedder/mobilenet_v3_small/float32/1/mobilenet_v3_small.tflite"
MODEL_SHA = "bbbb4c51a55a53905af1daec995ca1aae355046f8839bb8c9f5ce9271394bc40"
FIXTURES = {
    "portrait": ("https://storage.googleapis.com/mediapipe-assets/portrait.jpg",
                 "a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e"),
    "hands": ("https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg",
              "70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12"),
}
MAX_FIXTURE_BYTES = 3_000_000


def fetch(url, digest, cap):
    if url not in (MODEL_URL, *(u for u, _ in FIXTURES.values())):
        raise ValueError("unapproved official source URL")
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "storage.googleapis.com":
        raise ValueError("only official HTTPS Google Storage accepted")
    req = urllib.request.Request(url, headers={"User-Agent": "AppFactoryTinyAI-Wave48/1.0"})
    with urllib.request.urlopen(req, timeout=60) as response:
        if response.geturl() != url:
            raise ValueError("unexpected redirect from pinned official source")
        data = response.read(cap + 1)
    if not data or len(data) > cap or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("absent, oversized or SHA256-mismatched official asset")
    return data


def main():
    import cv2
    import mediapipe as mp
    import numpy as np

    row = next(m for m in json.loads((ROOT / "registry/MODELS.json").read_text())["models"]
               if m["id"] == MODEL_ID)
    if (row["source_artifact_url"] != MODEL_URL or row["pack_sha256"] != MODEL_SHA
            or row["pack_verified_bytes"] != 4_117_670):
        raise ValueError("registry/model identity mismatch")

    model = fetch(MODEL_URL, MODEL_SHA, MAX_BYTES - 1)
    if len(model) != row["pack_verified_bytes"]:
        raise ValueError("model byte count changed")
    print(json.dumps({"stage": "exact_model_verified", "model_id": MODEL_ID,
                      "pack_sha256": MODEL_SHA, "pack_bytes": len(model)}), flush=True)

    originals = {}
    fixtures_info = {}
    for key, (url, digest) in FIXTURES.items():
        data = fetch(url, digest, MAX_FIXTURE_BYTES)
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or min(bgr.shape[:2]) < 200:
            raise ValueError("official image fixture invalid")
        originals[key] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fixtures_info[key] = {"url": url, "sha256": digest, "bytes": len(data),
                              "shape": list(originals[key].shape)}

    def transforms(src):
        h, w = src.shape[:2]
        # Three known perturbations of each *actual* published photo.
        small = cv2.resize(src, (max(1, w * 4 // 5), max(1, h * 4 // 5)),
                           interpolation=cv2.INTER_AREA)
        resized = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        bright = np.clip(src.astype(np.float32) * 1.07, 0, 255).astype(np.uint8)
        border = 8
        cropped = cv2.resize(src[h * border // 100:h * (100-border) // 100,
                                 w * border // 100:w * (100-border) // 100],
                             (w, h), interpolation=cv2.INTER_LINEAR)
        return {"scale_80pct": resized, "brightness_107pct": bright,
                "center_crop_84pct": cropped}

    with tempfile.TemporaryDirectory(prefix="tinyai-embed-real-") as directory:
        path = Path(directory) / "mobilenet_v3_small.tflite"
        path.write_bytes(model)
        options = mp.tasks.vision.ImageEmbedderOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            l2_normalize=True, quantize=False,
        )
        with mp.tasks.vision.ImageEmbedder.create_from_options(options) as embedder:
            def vector(rgb):
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=np.ascontiguousarray(rgb, dtype=np.uint8))
                result = embedder.embed(image)
                if len(result.embeddings) != 1:
                    raise ValueError("unexpected embedding head count")
                vec = np.asarray(result.embeddings[0].embedding, dtype=np.float64).ravel()
                if vec.size != 1024 or not np.isfinite(vec).all():
                    raise ValueError("invalid or nonfinite image embedding")
                norm = np.linalg.norm(vec)
                if norm < 1e-8:
                    raise ValueError("zero image embedding norm")
                return vec / norm

            bases = {k: vector(v) for k, v in originals.items()}
            cross = float(np.dot(bases["portrait"], bases["hands"]))
            results = {}
            for name, source in originals.items():
                other = "hands" if name == "portrait" else "portrait"
                scores = {key: round(float(np.dot(bases[name], vector(aug))), 6)
                          for key, aug in transforms(source).items()}
                if min(scores.values()) <= cross + 0.02:
                    raise AssertionError(
                        f"{name}: augmented same-image similarity did not beat "
                        f"independent real photo by 0.02: {scores}; cross={cross}")
                results[name] = {"positive_similarity": scores,
                                 "negative_real_other_photo": other,
                                 "negative_real_similarity": round(cross, 6),
                                 "positive_wins": len(scores)}
            # A single blank negative is a control for degenerate constant image response.
            blank = np.full((256, 256, 3), 255, dtype=np.uint8)
            blank_vec = vector(blank)
            blanks = {name: round(float(np.dot(base, blank_vec)), 6)
                      for name, base in bases.items()}

    print(json.dumps({
        "result": "SOURCE_LOCKED_REAL_IMAGE_EMBEDDING_FIXTURE_PASS",
        "model_id": MODEL_ID, "runtime": f"Linux CPU MediaPipe Tasks {mp.__version__}",
        "model_sha256": MODEL_SHA, "model_bytes": len(model),
        "fixture_sources": fixtures_info, "cross_real_photo_cosine": round(cross, 6),
        "real_image_checks": results, "white_negative_cosine": blanks,
        "positive_comparisons": 6, "real_independent_negative_pairs": 1,
        "claim_scope": "fixed original portrait + hands images, three in-image transforms "
                       "each, unrelated real-photo negative and blank control; "
                       "NOT general semantic retrieval",
        "android_tested": False, "license_cleared": False, "consumer_integrated": False
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Real original-source Google selfie segmentation, tightly scoped Linux CPU regression.

No unrelated source, inferred license grant, Android test or broad accuracy claim.
"""
import hashlib
import io
import json
import urllib.request
from urllib.parse import urlparse

MODEL_ID = "TAI-043"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
MODEL_SHA = "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b"
MODEL_BYTES = 249537
PORTRAIT_URL = "https://storage.googleapis.com/mediapipe-assets/portrait.jpg"
PORTRAIT_SHA = "a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e"


def fetch(url, expected_hash, max_bytes):
    if url not in (MODEL_URL, PORTRAIT_URL) or urlparse(url).hostname != "storage.googleapis.com":
        raise ValueError("unapproved remote source")
    request = urllib.request.Request(url, headers={"User-Agent": "AppFactoryTinyAI-Wave2/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.geturl() != url:
            raise ValueError("redirected source")
        data = response.read(max_bytes + 1)
    if not data or len(data) > max_bytes or hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError("source missing, too large or SHA256 mismatch")
    return data


def main():
    import mediapipe as mp
    import numpy as np
    from PIL import Image

    model = fetch(MODEL_URL, MODEL_SHA, 9999999)
    if len(model) != MODEL_BYTES:
        raise AssertionError("official model size drift")
    photo = fetch(PORTRAIT_URL, PORTRAIT_SHA, 3_000_000)
    portrait = np.asarray(Image.open(io.BytesIO(photo)).convert("RGB"), dtype=np.uint8)
    blank = np.full((portrait.shape[0],portrait.shape[1],3),255,dtype=np.uint8)
    opts = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        output_confidence_masks=True,
        output_category_mask=False)
    with mp.tasks.vision.ImageSegmenter.create_from_options(opts) as segmenter:
        yes = segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                         data=np.ascontiguousarray(portrait)))
        no = segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                        data=np.ascontiguousarray(blank)))
    def mask_summary(result):
        masks = result.confidence_masks
        if not masks:
            raise AssertionError("no confidence mask")
        values = np.asarray(masks[-1].numpy_view(), dtype=np.float32)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise AssertionError("nonfinite or malformed segmentation")
        return {"shape":list(values.shape), "mean":float(values.mean()),
                "min":float(values.min()),"max":float(values.max()),
                "foreground_gt_half":float((values > 0.5).mean())}
    positive=mask_summary(yes)
    negative=mask_summary(no)
    print(json.dumps({"model_id":MODEL_ID,"model_bytes":len(model),"model_sha256":MODEL_SHA,
                      "portrait_sha256":PORTRAIT_SHA,"portrait_shape":list(portrait.shape),
                      "portrait_mask":positive,"blank_mask":negative,
                      "runtime":f"Linux CPU MediaPipe Tasks {mp.__version__}",
                      "android_tested":False,"rights_cleared":False},sort_keys=True),flush=True)
    # A true full-pipeline result must distinguish the portrait from a flat blank.
    if (positive["max"] - positive["min"] < 0.15 or
        positive["foreground_gt_half"] <= negative["foreground_gt_half"] + 0.02):
        raise AssertionError("portrait segmentation not distinguishable from blank")
    print("SOURCE_LOCKED_SELFIE_SEGMENTATION_REAL_IMAGE_PASS",flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Actual PaddleOCR PP-OCRv4 detector DB map+contours on a publisher demo image.

Discovery mode observes publisher demo SHA256; subsequent E3 admission requires
the same image to be SHA-pinned and explicit decoded-box assertions. This probe
is NOT recognition, annotated precision/recall, legal clearance, or Android.
"""
import argparse
import hashlib
import io
import json
import tempfile
from pathlib import Path

from scripts.paddle_ocr_cpu_infer import guarded_extract, read_verified_model
from scripts.paddle_ocr_pack_probe import fetch
from scripts.validate_registry import ROOT, MAX_BYTES

ID = "TAI-027"
DEMO_URL = "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/general_ocr_002.png"
MAX_DEMO_BYTES = 8_000_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-fixture-sha256")
    parser.add_argument("--observe-unpinned-image", action="store_true")
    args = parser.parse_args()
    if not (args.observe_unpinned_image or args.expected_fixture_sha256):
        parser.error("require --expected-fixture-sha256 or explicit discovery")
    if args.expected_fixture_sha256 and (
        len(args.expected_fixture_sha256) != 64 or
        any(x not in "0123456789abcdef" for x in args.expected_fixture_sha256)
    ):
        parser.error("invalid original fixture SHA256")

    import cv2
    import numpy as np
    import paddle
    from PIL import Image

    # Publisher model and archive content are already original SHA256-pinned
    # by the existing source reader; no unrestricted download helper.
    archive, members, _ = read_verified_model(ID)
    photo = fetch(DEMO_URL, MAX_DEMO_BYTES)
    fixture_hash = hashlib.sha256(photo).hexdigest()
    if args.expected_fixture_sha256 and fixture_hash != args.expected_fixture_sha256:
        raise ValueError("published OCR demo image changed; fail closed")
    try:
        image = Image.open(io.BytesIO(photo)).convert("RGB")
    except Exception as exc:
        raise ValueError("official image fixture invalid") from exc
    if min(image.size) < 100:
        raise ValueError("official OCR image unexpectedly small")

    def preprocess(src):
        # Official DB detector ImageNet mean and std; fixed 640x640 sampling
        # only for this bounded regression, not claim of full OCR deployment.
        rgb = np.asarray(src.resize((640, 640)), dtype=np.float32)
        bgr = rgb[..., ::-1] / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (bgr - mean) / std
        return np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)

    def decode_probability_map(pred):
        # This is a reduced DB segmentation screening, not official
        # polygon unclip, box score, or annotated IoU evaluation.
        prob = np.asarray(pred, dtype=np.float32)
        if prob.shape != (1, 1, 640, 640) or not np.isfinite(prob).all():
            raise ValueError(f"unrecognized DB output tensor: {prob.shape}")
        mask = (prob[0, 0] > 0.3).astype(np.uint8)
        found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in found:
            if cv2.contourArea(contour) < 25:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w > 3 and h > 3:
                boxes.append([int(x), int(y), int(w), int(h)])
        return {"boxes": sorted(boxes, key=lambda x: (x[1], x[0]))[:80],
                "box_count": len(boxes),
                "active_pixels": int(mask.sum()),
                "map_max": round(float(prob.max()), 6),
                "map_mean": round(float(prob.mean()), 6)}

    with tempfile.TemporaryDirectory(prefix="tinyai-paddle-db-") as directory:
        model_path, params_path = guarded_extract(archive, members, directory)
        # Deterministic complete model-pack identity: original archive is SHA-pinned
        # and every extracted member is included, not just model weights.
        pack_bytes = 0
        packed = hashlib.sha256()
        for asset in sorted(members, key=lambda a: a["path"]):
            raw = (Path(directory) / asset["path"]).read_bytes()
            if len(raw) != asset["bytes"]:
                raise ValueError("unpacked asset bytes do not match TAR index")
            pack_bytes += len(raw)
            packed.update(asset["path"].encode("utf-8") + b"\\x00" +
                          str(asset["bytes"]).encode("ascii") + b"\\x00" +
                          hashlib.sha256(raw).digest())
        if pack_bytes != 4_923_617 or pack_bytes >= MAX_BYTES:
            raise ValueError("unexpected full unpacked OCR model size")
        pack_sha256 = packed.hexdigest()
        model_row = next(x for x in json.loads((ROOT / "registry/MODELS.json").read_text())["models"] if x["id"] == ID)
        if model_row.get("pack_sha256") and (model_row["pack_sha256"] != pack_sha256 or model_row["pack_verified_bytes"] != pack_bytes):
            raise ValueError("complete OCR pack identity drift")
        config = paddle.inference.Config(str(model_path), str(params_path))
        config.disable_gpu()
        config.enable_new_ir(True)
        config.switch_ir_optim(False)
        config.disable_glog_info()
        config.set_cpu_math_library_num_threads(1)
        predictor = paddle.inference.create_predictor(config)
        inputs = predictor.get_input_names()
        outputs = predictor.get_output_names()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("unexpected detector tensor interface")
        def predict(src):
            tensor = preprocess(src)
            x = predictor.get_input_handle(inputs[0])
            x.reshape(tensor.shape)
            x.copy_from_cpu(tensor)
            predictor.run()
            return decode_probability_map(predictor.get_output_handle(outputs[0]).copy_to_cpu())
        positive = predict(image)
        blank = predict(Image.new("RGB", image.size, "white"))

    if args.expected_fixture_sha256:
        # Limited admission screen: show nonempty text-like regions on official
        # demo while pure blank does not return equal or more segmentation.
        if positive["box_count"] < 20 or positive["active_pixels"] < 10000 or blank["box_count"] != 0 or blank["active_pixels"] != 0:
            raise AssertionError("original OCR demo does not separate from blank")
    print(json.dumps({
        "result": "SOURCE_LOCKED_REAL_OCR_DETECTION_SCOPE_PASS" if args.expected_fixture_sha256 else
                  "OCR_REAL_IMAGE_SOURCE_DISCOVERY_NOT_E3",
        "model_id": ID,
        "official_source_image": DEMO_URL,
        "fixture_sha256": fixture_hash,
        "fixture_bytes": len(photo),
        "fixture_shape": [image.height, image.width],
        "model_unpacked_assets_bytes": pack_bytes,
        "model_complete_pack_sha256": pack_sha256,
        "pack_digest_method": "sha256(sorted path UTF8+NUL+size UTF8+NUL+raw per-file SHA256)",
        "test": "official source demo image vs same-size generated white blank; DB probability map and bounded contours; no manual ground-truth labels",
        "positive": positive,
        "negative_blank": blank,
        "runtime": f"Paddle {paddle.__version__} CPU Linux",
        "licensed_photo_for_redistribution": False,
        "model_weights_commercial_rights_cleared": False,
        "android_tested": False
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

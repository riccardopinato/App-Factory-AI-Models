#!/usr/bin/env python3
"""Source-bounded fetch + actual TFLite graph invocation from Google MediaPipe.

Publisher URLs are literal, official storage.googleapis.com only. A successful
synthetic graph invoke is NOT a quality benchmark, an Android runtime test, a
license review or certified detector with pre/postprocessing.
"""
import argparse
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlparse
from scripts.validate_registry import ROOT, MAX_BYTES

MODELS = {
    "TAI-034": "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/latest/yamnet.tflite",
    "TAI-035": "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
    "TAI-036": "https://storage.googleapis.com/mediapipe-models/image_embedder/mobilenet_v3_small/float32/1/mobilenet_v3_small.tflite",
}

def download(url, expected=None):
    if url not in MODELS.values() or urlparse(url).hostname != "storage.googleapis.com":
        raise ValueError("unapproved official artifact URL")
    request = urllib.request.Request(url, headers={"User-Agent": "AppFactoryTinyAI-Provenance/1.0"})
    with urllib.request.urlopen(request, timeout=50) as stream:
        if stream.geturl() != url:
            raise ValueError("unexpected redirect from pinned host")
        payload = stream.read(MAX_BYTES + 1)
    if not payload or len(payload) >= MAX_BYTES:
        raise ValueError("missing model or >=10,000,000 bytes")
    digest = hashlib.sha256(payload).hexdigest()
    if expected and digest != expected:
        raise ValueError("model SHA256 differs from trusted original")
    return payload, digest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True, choices=list(MODELS))
    parser.add_argument("--expected-sha256")
    parser.add_argument("--observe-unpinned", action="store_true")
    args = parser.parse_args()
    if not args.expected_sha256 and not args.observe_unpinned:
        parser.error("trusted SHA-256 or explicit discovery required")
    if args.expected_sha256 and (len(args.expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in args.expected_sha256)):
        parser.error("expected_sha256 must be lowercase hex")
    entries=json.loads((ROOT/"registry/MODELS.json").read_text())["models"]
    entry=next(m for m in entries if m["id"] == args.model_id)
    if entry["source_artifact_url"] != MODELS[args.model_id]:
        raise ValueError("catalog source URL mismatch")
    blob,digest=download(MODELS[args.model_id],args.expected_sha256)
    print(json.dumps({"stage":"source_verified" if args.expected_sha256 else "source_discovery",
                      "model_id":args.model_id,"bytes":len(blob),"sha256":digest,
                      "source":MODELS[args.model_id]}),flush=True)
    import numpy as np
    from tflite_runtime.interpreter import Interpreter
    with tempfile.TemporaryDirectory(prefix="tinyai-official-") as directory:
        path=Path(directory)/"model.tflite"
        path.write_bytes(blob)
        try:
            it=Interpreter(model_path=str(path),num_threads=1)
            it.allocate_tensors()
            input_meta=it.get_input_details()
            outputs_meta=it.get_output_details()
            if len(input_meta)!=1:
                raise ValueError("only one input tensor supported in this source probe")
            item=input_meta[0]
            shape=[int(v) for v in item["shape"]]
            if any(v < 1 for v in shape):
                # YAMNet models can have dynamic audio length; one 0.975s frame
                shape=[15600 if v<1 and i==len(shape)-1 else 1 if v<1 else v for i,v in enumerate(shape)]
                it.resize_tensor_input(item["index"],shape,strict=False)
                it.allocate_tensors()
                item=it.get_input_details()[0]
            shape=[int(v) for v in item["shape"]]
            if np.prod(shape)>5_000_000:
                raise ValueError("model input larger than bounded synthetic test")
            array=np.zeros(shape,dtype=item["dtype"])
            it.set_tensor(item["index"],array)
            it.invoke()
            result=[it.get_tensor(x["index"]) for x in it.get_output_details()]
            if not result or any(not np.isfinite(x.astype("float32")).all() for x in result):
                raise ValueError("no outputs or nonfinite output tensor")
            summary={"result":"PINNED_TFLITE_GRAPH_INFERENCE_PASS" if args.expected_sha256 else "OFFICIAL_MODEL_DISCOVERY_GRAPH_PASS",
                     "id":args.model_id,"bytes":len(blob),"sha256":digest,
                     "input_shape":shape,"input_dtype":str(array.dtype),
                     "outputs":[{"shape":list(x.shape),"dtype":str(x.dtype),"size":int(x.size)} for x in result],
                     "runtime":"Linux CPU tflite-runtime 2.14.0; zero-feature synthetic input",
                     "language_or_accuracy_tested":False,"android_tested":False,
                     "license_cleared":False}
        except (ValueError,RuntimeError) as exc:
            summary={"result":"HOLD_RUNTIME_OR_GRAPH_INCOMPATIBLE_NOT_INFERENCE",
                     "id":args.model_id,"bytes":len(blob),"sha256":digest,
                     "exception_type":type(exc).__name__,"reason":str(exc)[:900],
                     "license_cleared":False,"android_tested":False}
    print(json.dumps(summary,sort_keys=True),flush=True)
if __name__ == "__main__":
    main()

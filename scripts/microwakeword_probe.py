#!/usr/bin/env python3
"""Real TFLite interpreter graph smoke for pinned ESPHome microWakeWord v2.
Synthetic feature input != spoken keyword or VAD accuracy verification.
"""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.pack_store import read_manifest, verify_files
from scripts.validate_registry import ROOT

NAMES = {"TAI-029": "okay_nabu", "TAI-030": "vad", "TAI-031": "hey_jarvis", "TAI-032": "hey_mycroft"}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True, choices=list(NAMES))
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--expected-model-sha256")
    parser.add_argument("--observe-unpinned", action="store_true")
    args = parser.parse_args()
    if not args.expected_model_sha256 and not args.observe_unpinned:
        parser.error("pinned digest or explicit discovery flag required")
    root = Path(args.source_dir)
    manifest = read_manifest(root / "pack.json")
    verify_files(manifest, root)
    entry = next(m for m in json.loads((ROOT / "registry" / "MODELS.json").read_text())["models"] if m["id"] == args.model_id)
    digest = hashlib.sha256()
    for a in manifest["assets"]:
        digest.update(a["path"].encode("utf-8") + b"\x00" + str(a["bytes"]).encode("ascii") + b"\x00" + bytes.fromhex(a["sha256"]))
    full_pack_sha = digest.hexdigest()
    if entry.get("pack_sha256") and full_pack_sha != entry["pack_sha256"]:
        raise ValueError("multi-asset pack checksum mismatch")
    name = NAMES[args.model_id]
    model_data = (root / "assets" / f"{name}.tflite").read_bytes()
    model_sha = hashlib.sha256(model_data).hexdigest()
    if args.expected_model_sha256 and model_sha != args.expected_model_sha256:
        raise ValueError("pinned model SHA-256 mismatch")
    config_data = (root / "assets" / f"{name}.json").read_bytes()
    config = json.loads(config_data)
    if config["type"] != "micro" or config["model"] != f"{name}.tflite" or config["version"] != 2:
        raise ValueError("model manifest mismatch")
    import numpy as np
    from tflite_runtime.interpreter import Interpreter
    runtime = Interpreter(model_path=str(root / "assets" / f"{name}.tflite"), num_threads=1)
    runtime.allocate_tensors()
    inputs = []
    for detail in runtime.get_input_details():
        shape = [max(1, int(n)) for n in detail["shape"]]
        arr = np.zeros(shape, dtype=detail["dtype"])
        if np.issubdtype(arr.dtype, np.integer):
            scale, zero_point = detail.get("quantization", (0.0, 0))
            if scale: arr.fill(zero_point)
        runtime.set_tensor(detail["index"], arr)
        inputs.append({"shape": shape, "dtype": str(arr.dtype)})
    runtime.invoke()
    outputs = []
    for detail in runtime.get_output_details():
        arr = runtime.get_tensor(detail["index"])
        if arr.size == 0 or not np.isfinite(arr.astype(np.float32)).all():
            raise ValueError("nonfinite model output")
        outputs.append({"shape": list(arr.shape), "dtype": str(arr.dtype)})
    print(json.dumps({
        "result": "PINNED_TFLITE_GRAPH_INFERENCE_PASS" if args.expected_model_sha256 else "SOURCE_PINNED_TFLITE_GRAPH_DISCOVERY",
        "model_id": args.model_id, "model_sha256": model_sha, "pack_sha256": full_pack_sha,
        "model_bytes": len(model_data), "manifest_bytes": len(config_data),
        "inputs": inputs, "outputs": outputs,
        "wake_word": config.get("wake_word"), "trained_languages": config.get("trained_languages"),
        "test_type": "zero-feature synthetic graph invoke (NOT audio detection quality)",
        "android_tested": False, "runtime": "Linux Python tflite_runtime 2.14.0"
    }, sort_keys=True))

if __name__ == "__main__":
    main()

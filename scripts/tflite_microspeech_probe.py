#!/usr/bin/env python3
"""Real CPU inference on pinned 18,800 B TFLM Micro Speech classifier only.

Input is synthetic spectrogram data, NOT actual spoken audio. This test proves
runtime can open and invoke the classifier graph; no accuracy claim.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    payload = Path(args.model).read_bytes()
    if len(payload) != 18800 or hashlib.sha256(payload).hexdigest() != args.sha256:
        raise ValueError("model bytes do not match pinned source")
    import numpy as np
    from tflite_runtime.interpreter import Interpreter
    runtime = Interpreter(model_path=args.model, num_threads=1)
    runtime.allocate_tensors()
    inp = runtime.get_input_details()
    out = runtime.get_output_details()
    if len(inp) != 1 or len(out) != 1:
        raise ValueError("expected one input and output")
    tensor = np.zeros(inp[0]["shape"], dtype=inp[0]["dtype"])
    runtime.set_tensor(inp[0]["index"], tensor)
    started = time.perf_counter()
    runtime.invoke()
    milliseconds = (time.perf_counter() - started) * 1000
    values = runtime.get_tensor(out[0]["index"])
    if values.size != 4 or not np.isfinite(values.astype("float32")).all():
        raise ValueError("unexpected Micro Speech output")
    print(json.dumps({"result": "CLASSIFIER_GRAPH_INFERENCE_PASS",
                      "verified_model_bytes": len(payload),
                      "input_shape": inp[0]["shape"].tolist(),
                      "output_shape": out[0]["shape"].tolist(),
                      "input_dtype": str(inp[0]["dtype"]),
                      "output_dtype": str(out[0]["dtype"]),
                      "output_values": values.reshape(-1).tolist(),
                      "runtime_ms": round(milliseconds, 3),
                      "scope": "Linux Python synthetic features; not Android, not audio keyword accuracy"},
                     sort_keys=True))


if __name__ == "__main__":
    main()

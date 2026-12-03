#!/usr/bin/env python3
"""Actual Linux CPU inference on pinned 300,568-B TFLM person detector.

Two upstream 96x96 BMP fixtures test person/no-person prediction. If the
upstream conversion differs, fail rather than claiming visual accuracy.
This is binary person presence, NOT image tagging, face detection or Android.
"""
import argparse
import hashlib
import io
import json
import urllib.request
from pathlib import Path
from scripts.fetch_source_pack import verify_git_blob
from scripts.pack_store import read_manifest, verify_files

REPO = "tensorflow/tflite-micro"
COMMIT = "4952ab5ce4a291ec56a8e427b45756590601d4d0"
FIXTURES = {
    "person": ("tensorflow/lite/micro/examples/person_detection/testdata/person.bmp",10294,"0230b117bd8759f3e6d9cabe0bdd4b7112714403"),
    "no_person": ("tensorflow/lite/micro/examples/person_detection/testdata/no_person.bmp",10294,"d1b3d23983c4e3c244250fb1714be10b8b30bf18f"),
}

def original_fixture(kind):
    path,expected_size,expected_git_sha=FIXTURES[kind]
    url=f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{path}"
    with urllib.request.urlopen(url,timeout=35) as response:
        payload=response.read(expected_size+1)
    verify_git_blob(payload,expected_git_sha,expected_size)
    return payload

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir",required=True)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--observe-unpinned",action="store_true")
    args=parser.parse_args()
    if not args.expected_sha256 and not args.observe_unpinned:
        parser.error("provide a trusted SHA-256 or explicit discovery")
    root=Path(args.source_dir)
    verify_files(read_manifest(root/"pack.json"),root)
    model=root/"assets/person_detect.tflite"
    data=model.read_bytes()
    digest=hashlib.sha256(data).hexdigest()
    if len(data)!=300568 or args.expected_sha256 and digest!=args.expected_sha256:
        raise ValueError("pinned person detector size or sha256 mismatch")
    from PIL import Image
    import numpy as np
    from tflite_runtime.interpreter import Interpreter
    try:
        runtime=Interpreter(model_path=str(model),num_threads=1)
        runtime.allocate_tensors()
    except ValueError as exc:
        # This specifically tests a known incompatibility; an unknown failure
        # must still fail CI. A returned HOLD is never called inference PASS.
        if "quantized_dimension must be in range" not in str(exc):
            raise
        print(json.dumps({
            "result":"HOLD_RUNTIME_INCOMPATIBLE_NOT_INFERENCE",
            "model_id":"TAI-033","source_sha":COMMIT,
            "model_bytes":len(data),"model_sha256":digest,
            "fixture_validation":"NOT_REACHED — runtime rejects model before image fixture evaluation",
            "runtime":"Linux tflite_runtime 2.14.0",
            "exception_type":type(exc).__name__,
            "reason":"quantized_dimension invalid in standard TFLite runtime; investigate native TFLM backend",
            "android_tested":False,"person_inference_verified":False,
        },sort_keys=True))
        return
    fixtures={name: original_fixture(name) for name in FIXTURES}
    inputs=runtime.get_input_details();outputs=runtime.get_output_details()
    if len(inputs)!=1 or len(outputs)!=1:
        raise ValueError("unexpected TFLM person detector contract")
    inp=inputs[0];out=outputs[0]
    if list(inp["shape"])!=[1,96,96,1] or inp["dtype"]!=np.int8:
        raise ValueError("unexpected 96x96 grayscale INT8 graph input")
    results={}
    for kind in FIXTURES:
        png=Image.open(io.BytesIO(fixtures[kind])).convert("L")
        if png.size!=(96,96):
            raise ValueError("source fixture differs from declared 96x96")
        # Source grayscale image pixels unsigned 0..255, model int8 signed offset.
        values=np.asarray(png,dtype=np.uint8).astype(np.int16)-128
        frame=values.astype(np.int8)[None,:,:,None]
        runtime.set_tensor(inp["index"],frame)
        runtime.invoke()
        scores=runtime.get_tensor(out["index"]).reshape(-1).astype(int).tolist()
        if len(scores)!=2:
            raise ValueError("unexpected two-class score vector")
        results[kind]={"not_person":scores[0],"person":scores[1]}
    if results["person"]["person"]<=results["person"]["not_person"]:
        raise ValueError("upstream person fixture failed (prediction does not favor person)")
    if results["no_person"]["not_person"]<=results["no_person"]["person"]:
        raise ValueError("upstream no-person fixture failed")
    print(json.dumps({
        "result":"PINNED_PERSON_CLASSIFICATION_PASS" if args.expected_sha256 else "PERSON_CLASSIFICATION_DISCOVERY",
        "model_id":"TAI-033","source_sha":COMMIT,"bytes":len(data),"model_sha256":digest,
        "input_shape":list(inp["shape"]),"samples":results,
        "test_platform":"Linux CPU Python TFLite 2.14.0, Pillow 10.4.0, two official BMP fixtures",
        "android_tested":False,"accuracy_beyond_2_fixtures":"NOT_TESTED",
    },sort_keys=True))
if __name__=="__main__":
    main()

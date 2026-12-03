#!/usr/bin/env python3
"""PINNED full MobileNetV2 quant INT8 classification on Google Coral cat.bmp.

References original Google Coral exact commit, official classification_test_cases.csv:
mobilenet_v2_1.0_224_quant.tflite,cat.bmp,1.0,0:0:0,false,0.7,3,286.
Model+label bytes verified separately by the shared source pack fetcher.
"""
import argparse
import hashlib
import io
import json
import urllib.request
from pathlib import Path
from scripts.fetch_source_pack import verify_git_blob
from scripts.pack_store import read_manifest, verify_files
from scripts.validate_registry import ROOT

SOURCE_COMMIT = "5020de9386ff370dcc1f63291a2d0f98eeb98adb"
FIXTURE_PATH = "test_data/cat.bmp"
FIXTURE_SIZE = 523914
FIXTURE_GIT_BLOB = "dd884c03a0fdfc254e8c47a965e6bcca867f1f75"
EXPECTED_CAT_CLASS = 286

def get_fixture():
    url = f"https://raw.githubusercontent.com/google-coral/edgetpu/{SOURCE_COMMIT}/{FIXTURE_PATH}"
    with urllib.request.urlopen(url,timeout=35) as f:
        data=f.read(FIXTURE_SIZE+1)
    verify_git_blob(data,FIXTURE_GIT_BLOB,FIXTURE_SIZE)
    return data

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir",required=True)
    parser.add_argument("--model-sha256")
    parser.add_argument("--observe-unpinned",action="store_true")
    args=parser.parse_args()
    if not args.model_sha256 and not args.observe_unpinned:
        parser.error("must use recorded SHA256 or explicit discovery")
    root=Path(args.source_dir)
    manifest=read_manifest(root/"pack.json")
    verify_files(manifest,root)
    digest = hashlib.sha256()
    for asset in manifest["assets"]:
        digest.update(asset["path"].encode("utf-8") + b"\x00" + str(asset["bytes"]).encode("ascii") + b"\x00" + bytes.fromhex(asset["sha256"]))
    full_pack_sha = digest.hexdigest()
    entry = next(m for m in json.loads((ROOT/"registry/MODELS.json").read_text())["models"] if m["id"]=="TAI-008")
    if entry.get("pack_sha256") and entry["pack_sha256"] != full_pack_sha:
        raise ValueError("multi-asset model and label pack checksum mismatch")
    model=root/"assets/mobilenet_v2_1.0_224_quant.tflite"
    labels=root/"assets/imagenet_labels.txt"
    data=model.read_bytes()
    sha=hashlib.sha256(data).hexdigest()
    if args.model_sha256 and sha!=args.model_sha256:
        raise ValueError("actual weights differ from pinned source model")
    raw_labels=labels.read_text()
    if "286" not in raw_labels or "cat" not in raw_labels.lower():
        raise ValueError("unexpected Imagenet label file")
    print(json.dumps({"stage":"source_verified" if args.model_sha256 else "source_discovery",
                      "model_bytes":len(data),"label_bytes":labels.stat().st_size,
                      "model_sha256":sha,"labels_sha256":hashlib.sha256(labels.read_bytes()).hexdigest(),"pack_sha256":full_pack_sha}),flush=True)
    from PIL import Image,ImageOps
    import numpy as np
    from tflite_runtime.interpreter import Interpreter
    runtime=Interpreter(model_path=str(model),num_threads=1)
    runtime.allocate_tensors()
    inp=runtime.get_input_details();out=runtime.get_output_details()
    if len(inp)!=1 or len(out)!=1:
        raise ValueError("unexpected classifier input/output count")
    x=inp[0]
    if list(x["shape"])!=[1,224,224,3]:
        raise ValueError("expected MobileNetV2 RGB 224x224 graph")
    img=Image.open(io.BytesIO(get_fixture())).convert("RGB")
    frame=ImageOps.fit(img,(224,224),method=Image.Resampling.BILINEAR)
    raw=np.array(frame)
    if x["dtype"]!=np.uint8:
        raise ValueError("expected unsigned 8-bit RGB inputs")
    runtime.set_tensor(x["index"],raw[None,:,:,:].astype(np.uint8))
    runtime.invoke()
    outarr=runtime.get_tensor(out[0]["index"]).reshape(-1)
    if outarr.size not in (1000,1001):
        raise ValueError("expected 1000/1001-class model")
    top3=[int(v) for v in np.argsort(outarr.astype(np.float32))[-3:][::-1]]
    # The official test CSV uses top-k 3 and expected class 286.
    if EXPECTED_CAT_CLASS not in top3:
        raise ValueError(f"official cat fixture expected class 286 in top3, got {top3}")
    result={"result":"PINNED_MOBILENETV2_REAL_CAT_CLASSIFICATION_PASS" if args.model_sha256 else "SOURCE_PINNED_MOBILENETV2_CAT_DISCOVERY",
            "source_commit":SOURCE_COMMIT,"model_bytes":len(data),"model_sha256":sha,"pack_sha256":full_pack_sha,
            "fixture_sha256":hashlib.sha256(get_fixture()).hexdigest(),
            "top3_indexes":top3,"expected_class":EXPECTED_CAT_CLASS,
            "input_shape":[1,224,224,3],"output_classes":int(outarr.size),
            "runtime":"Linux CPU Python tflite-runtime 2.14.0, Pillow 10.4.0",
            "android_tested":False,"general_accuracy_certified":False}
    print(json.dumps(result,sort_keys=True),flush=True)
if __name__=="__main__":
    main()

#!/usr/bin/env python3
"""Retrieve the TWO real upstream TAI-052 models, SHA-pinned to E3 registry.

No third-party weights are committed or redistributed through GitHub Actions.
"""
import argparse
import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path
from scripts.validate_registry import ROOT

BASE="https://storage.googleapis.com/download.tensorflow.org/models/tflite/task_library/style_transfer/ios/"
FILES=(
    "magenta_arbitrary-image-stylization-v1-256_int8_prediction_1.tflite",
    "magenta_arbitrary-image-stylization-v1-256_int8_transfer_1.tflite",
)

def prepare(output):
    registry=json.loads((ROOT/"registry/MODELS.json").read_text())
    model=next(m for m in registry["models"] if m["id"]=="TAI-052")
    if model["evidence_level"]!="E3" or len(model["source_assets"])!=2:
        raise ValueError("not original existing E3 two-stage model")
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    target=output/"TAI-052"
    if target.exists():
        raise ValueError("target exists; choose an empty output directory")
    records=[]
    with tempfile.TemporaryDirectory(prefix=".e3-style-",dir=output) as d:
        path=Path(d)
        for name,original in zip(FILES,model["source_assets"]):
            if original["path"]!=name or original["bytes"]>=10_000_000:
                raise ValueError("source entry does not match registered TAI-052 checkpoint")
            request=urllib.request.Request(BASE+name,headers={"User-Agent":"AppFactory-TinyAI-E3-Style/1"})
            with urllib.request.urlopen(request,timeout=80) as stream:
                data=stream.read(original["bytes"]+1)
                if stream.geturl()!=BASE+name:
                    raise ValueError("unexpected upstream redirect")
            digest=hashlib.sha256(data).hexdigest()
            if len(data)!=original["bytes"] or digest!=original["sha256"]:
                raise ValueError("publisher model source bytes changed")
            (path/name).write_bytes(data)
            records.append({"file":name,"bytes":len(data),"sha256":digest})
        (path/"app-pack.json").write_text(json.dumps({
            "id":"TAI-052","assets":records,"model_count":2,
            "original_E3":True,"android_E4":False,
            "redistribution_authorized":False,
        },indent=2)+"\n")
        os.replace(path,target)
    return target

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output-dir",required=True)
    a=p.parse_args()
    print("SOURCE_SHA256_E3_TWO_STAGE_PASS",prepare(a.output_dir))

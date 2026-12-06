#!/usr/bin/env python3
"""FastTrack 7.0: genuine Linux CPU TFLite inference for 5 source-pinned candidates.

Quality gate is intentionally closed: three upstream pictures are NOT an
independent labeled benchmark; no E3 from a one-image smoke experiment.
"""
import argparse
import hashlib
import io
import json
import urllib.request
from pathlib import Path
import numpy as np
from PIL import Image
from scripts.fasttrack70_source_discovery import MANIFEST, validate_document

FIXTURES={
    "cat.bmp":("dd884c03a0fdfc254e8c47a965e6bcca867f1f75",523914),
    "bird.bmp":("b544b65b2221cd249863ee1ea7077ec1535ad8ce",526986),
    "hot_dog.jpg":("ae5358e4fb1cd2b779cebaae1dc9466f63dcbdc6",200930),
    "imagenet_labels.txt":("0f975ffd415baaea2267b4363717daff56451ad0",21686),
}
CAP=10_000_000

def git_blob(data):
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\x00"+data).hexdigest()

def verified_download(commit,name,expected_sha,expected_size):
    if "/" in name or not name or len(commit)!=40:raise ValueError("unapproved source path")
    url=f"https://raw.githubusercontent.com/google-coral/test_data/{commit}/{name}"
    req=urllib.request.Request(url,headers={"User-Agent":"AppFactory-TinyAI-FT70/1"})
    with urllib.request.urlopen(req,timeout=80) as resp:
        data=resp.read(min(CAP,expected_size)+1)
    if len(data)!=expected_size or git_blob(data)!=expected_sha:
        raise ValueError(f"source hash/size mismatch: {name}")
    return data

def prepare(image,input_meta):
    shape=list(map(int,input_meta["shape"]))
    if len(shape)!=4 or shape[0]!=1 or shape[-1]!=3 or shape[1]<16 or shape[2]<16:
        raise ValueError("not a supported RGB image classifier")
    img=np.asarray(Image.open(io.BytesIO(image)).convert("RGB").resize((shape[2],shape[1])),dtype=np.float32)
    dtype=input_meta["dtype"]
    scale,zero=input_meta["quantization"]
    rule="raw_uint8"
    if dtype in (np.int8,np.uint8):
        if scale<=0:raise ValueError("invalid input quantization")
        # Inspect actual model input contract. These heuristics are diagnostic,
        # not sufficient for a fully documented official preprocessing pipeline.
        if scale < .015:
            img=img/127.5-1.0;rule="minus1_plus1"
        elif scale < .5:
            img=img/255.0;rule="zero_one"
        qmin,qmax=np.iinfo(dtype).min,np.iinfo(dtype).max
        img=np.clip(np.rint(img/scale+zero),qmin,qmax).astype(dtype)
    elif dtype==np.float32:
        img=(img/127.5-1.0).astype(dtype);rule="float_minus1_plus1"
    else:raise ValueError("unexpected TFLite input dtype")
    return img[None,:,:,:],rule

def run(name):
    from tflite_runtime.interpreter import Interpreter
    d=json.loads(MANIFEST.read_text())
    rows=validate_document(d)
    row=next((x for x in rows if x["source_path"]==name and x["selected_for_cpu_probe"]),None)
    if row is None:raise ValueError("not one of five pinned chosen models")
    commit=d["source_commit"]
    blob=verified_download(commit,name,row["source_git_blob_sha1"],row["source_bytes"])
    source_sha=hashlib.sha256(blob).hexdigest()
    assets={}
    for filename,(sha,size) in FIXTURES.items():
        assets[filename]=verified_download(commit,filename,sha,size)
    labels=assets["imagenet_labels.txt"].decode("utf-8-sig").splitlines()
    result={"id":row["discovery_id"],"name":name,"source_commit":commit,
            "source_blob_sha1":row["source_git_blob_sha1"],"model_sha256":source_sha,
            "model_bytes":len(blob),"label_map_sha256":hashlib.sha256(assets["imagenet_labels.txt"]).hexdigest(),
            "complete_nonruntime_pack_bytes":len(blob)+len(assets["imagenet_labels.txt"]),
            "fixture_sha256":{n:hashlib.sha256(raw).hexdigest() for n,raw in assets.items() if n!="imagenet_labels.txt"},
            "cpu_inference_invoked":False,"quality_gate_pass":False,"e3_promoted":False,
            "commercial_rights_approved":False,"heldout_independent_corpus":False,
            "scope":"linux_cpu_preliminary_image_smoke_only","observations":[]}
    try:
        it=Interpreter(model_content=blob,num_threads=2)
        it.allocate_tensors()
        inputs=it.get_input_details();outputs=it.get_output_details()
        if len(inputs)!=1 or len(outputs)!=1:raise ValueError("not single input/output image classifier")
        inp=inputs[0];out=outputs[0]
        if len(labels)<1000:raise ValueError("missing full ImageNet labels")
        for filename in ("cat.bmp","bird.bmp","hot_dog.jpg"):
            prepared,rule=prepare(assets[filename],inp)
            it.set_tensor(inp["index"],prepared)
            it.invoke()
            raw=it.get_tensor(out["index"]).reshape(-1).astype(np.float32)
            if raw.size not in (1000,1001):raise ValueError(f"unknown output classes: {raw.size}")
            if out["dtype"] in (np.int8,np.uint8):
                scale,zero=out["quantization"]
                if scale<=0:raise ValueError("bad output quantization")
                raw=(raw-zero)*scale
            idx=np.argsort(raw)[-5:][::-1]
            # Models/label files may use background indexing; keep both numeric
            # index and descriptive candidate name, never assert calibrated top1.
            result["observations"].append({"fixture":filename,"preprocess_heuristic":rule,
                "top5":[{"index":int(i),"score":round(float(raw[i]),6),
                         "label_hint":labels[int(i)] if int(i)<len(labels) else ""} for i in idx]})
        result["cpu_inference_invoked"]=True
        result["input_dtype"]=str(inp["dtype"])
        result["output_dtype"]=str(out["dtype"])
        result["input_shape"]=list(map(int,inp["shape"]))
        result["output_shape"]=list(map(int,out["shape"]))
        print("FASTTRACK70_CPU_INFERENCE_OK "+name,flush=True)
    except (ValueError,RuntimeError) as exc:
        result["hold_reason"]="RUNTIME_OR_INPUT_CONTRACT: "+str(exc)
        print("FASTTRACK70_RUNTIME_HOLD "+name+" "+str(exc),flush=True)
    result["limitations"]="No independent ImageNet holdout, preprocessor calibration, complete class alignment, commercial weights rights, Android or statistical quality. Not an E3 certificate."
    outpath=Path("build/fasttrack70/cpu")/(name+".json")
    outpath.parent.mkdir(parents=True,exist_ok=True)
    outpath.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print("FASTTRACK70_CPU_REPORT "+json.dumps({k:result[k] for k in ("name","model_sha256","complete_nonruntime_pack_bytes","cpu_inference_invoked","quality_gate_pass","e3_promoted")},sort_keys=True),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True)
    run(p.parse_args().model)

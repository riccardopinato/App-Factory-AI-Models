#!/usr/bin/env python3
"""Real original TFLite INT8 MobileNetV3-Small source and limited image proof.

Uses a precisely identified Hugging Face model-commit SHA (recorded in the
artifact) and tests two official original photos; NOT an Android benchmark or
general ImageNet accuracy certification.
"""
import argparse
import hashlib
import io
import json
import urllib.request
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

REPO = "Arm/mobilenet-v3-small-int8-litert"
FILE = "mobilenet_v3_small_android_litert_optimized.tflite"
LIMIT = 10_000_000
IMAGE_URLS = (
  "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg",
  "https://storage.googleapis.com/download.tensorflow.org/example_images/YellowLabradorLooking_new.jpg",
)
# First dog is documented as Samoyed in PyTorch Hub; second is the Google
# Labrador reference from TensorFlow image classifier demonstrations.
DOG_IMAGENET_RANGE = (151,268)


def decode(url):
    request = urllib.request.Request(url, headers={"User-Agent":"TinyAI-Mobilenet-E3-Original/1"})
    with urllib.request.urlopen(request,timeout=60) as f:
        payload = f.read(3_000_001)
    if not payload or len(payload)>3_000_000:
        raise ValueError("unapproved fixture size")
    image = Image.open(io.BytesIO(payload)).convert("RGB")
    # ImageNet preprocessing, shortest edge=232 and center crop 224
    w,h=image.size
    nw=round(w*232/min(w,h));nh=round(h*232/min(w,h))
    image=image.resize((nw,nh),Image.Resampling.BICUBIC)
    left=(nw-224)//2;top=(nh-224)//2
    image=image.crop((left,top,left+224,top+224))
    return np.asarray(image,dtype=np.float32),hashlib.sha256(payload).hexdigest()


def run(output):
    import tflite_runtime.interpreter as tflite
    from huggingface_hub import HfApi, hf_hub_download
    api=HfApi()
    info=api.model_info(REPO)
    revision=info.sha
    if not isinstance(revision,str) or len(revision)!=40:
        raise ValueError("need immutable HF commit SHA")
    model_path=Path(hf_hub_download(REPO,FILE,revision=revision))
    payload=model_path.read_bytes()
    if not 0<len(payload)<LIMIT:
        raise ValueError("checkpoint violates strictly <10MB total model weight pack")
    interpreter=tflite.Interpreter(model_content=payload,num_threads=2)
    interpreter.allocate_tensors()
    inp=interpreter.get_input_details()[0]
    out=interpreter.get_output_details()[0]
    shape=tuple(inp["shape"])
    if shape!=(1,224,224,3):
        raise ValueError(f"unapproved MobileNet input shape {shape}")
    if inp["dtype"] not in (np.int8,np.uint8):
        raise ValueError("named INT8 checkpoint has no full quantized image input")
    if out["shape"][-1] not in (1000,1001):
        raise ValueError("unapproved ImageNet class count")
    scale,zp=inp["quantization"]
    if scale<=0:raise ValueError("not quantized input")
    # Fixed quantization interpretation from TFLite metadata, never tune to photos.
    def prepare(rgb):
        if scale >=.1:
            val=rgb
            normalization="raw_0_255"
        else:
            val=(rgb/127.5)-1.0
            normalization="mobilenet_minus1_plus1"
        q=np.round(val/scale+zp)
        bounds=(-128,127) if inp["dtype"]==np.int8 else (0,255)
        return np.clip(q,*bounds).astype(inp["dtype"]),normalization
    samples=[]
    for url in IMAGE_URLS:
        rgb,photo_sha=decode(url)
        model_input,norm=prepare(rgb)
        interpreter.set_tensor(inp["index"],model_input[np.newaxis,...])
        interpreter.invoke()
        scores=interpreter.get_tensor(out["index"]).reshape(-1).astype(np.float64)
        out_scale,out_zero=out["quantization"]
        if out_scale>0:
            scores=(scores-out_zero)*out_scale
        if not np.all(np.isfinite(scores)):
            raise ValueError("nonfinite model output")
        # For ImageNet 1001-class models, index 0 is BACKGROUND.
        offset=1 if len(scores)==1001 else 0
        top=np.argsort(scores)[::-1][:5].tolist()
        samples.append({"url":url,"sha256":photo_sha,"normalization":norm,
                        "top5_classes":[int(x-offset) for x in top],
                        "top5_scores":[round(float(scores[x]),6) for x in top],
                        "dog_class_top5":any(DOG_IMAGENET_RANGE[0]<=x-offset<=DOG_IMAGENET_RANGE[1] for x in top)})
    blank=np.full((224,224,3),255,dtype=np.float32)
    inp_blank,_=prepare(blank)
    interpreter.set_tensor(inp["index"],inp_blank[None]);interpreter.invoke()
    bs=interpreter.get_tensor(out["index"])
    if not np.all(np.isfinite(bs)):
        raise ValueError("blank negative model output invalid")
    record={
      "model_id":"TAI-003","model_source_repo":REPO,"model_source_revision":revision,
      "model_file":FILE,"model_bytes":len(payload),"model_sha256":hashlib.sha256(payload).hexdigest(),
      "input_quantization":{"dtype":str(inp["dtype"]),"scale":float(scale),"zero":int(zp)},
      "output_quantization":{"dtype":str(out["dtype"]),"scale":float(out_scale),"zero":int(out_zero)},
      "original_photos":samples,
      "blank_negative_executed":True,
      "dog_group_top5_pass":all(s["dog_class_top5"] for s in samples),
      "actual_int8_tflite_cpu":True,
      "quality_gate_pass":all(s["dog_class_top5"] for s in samples),
      "scope":"Two real official dog photographs, top5 ImageNet dog-class group, white control; Linux CPU",
      "limits":"Not general ImageNet benchmark, no physical Android test, no distribution rights verdict, no E4/E5",
      "E3_promoted":False
    }
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:record[k] for k in ("model_id","model_source_revision","model_bytes","model_sha256","dog_group_top5_pass","original_photos")},sort_keys=True))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.output)


if __name__=="__main__":
    main()

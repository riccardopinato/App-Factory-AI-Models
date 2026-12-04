#!/usr/bin/env python3
"""Original NXP/TensorFlow DeepLabV3 MobileNetV2 INT8 and PASCAL VOC ground truth.

Only exact original segmentation images and palette-index label masks may
produce an E3 quality gate; no synthetic boxes or unlabelled visual smoke tests.
"""
import hashlib
import io
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin,urlparse
from urllib.request import Request,urlopen
import numpy as np
from PIL import Image
from huggingface_hub import HfApi,hf_hub_download
from tflite_runtime.interpreter import Interpreter

REPO="nxp/deeplabv3-imx"
MODEL="original_model/deeplabv3_quant.tflite"
TFHUB="https://tfhub.dev/sayakpaul/lite-model/deeplabv3-mobilenetv2_dm05-int8/1/default/2?lite-format=tflite"
VOC="https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/segexamples/index.html"
LIMIT=10_000_000


def download(url,size_limit=4_000_000):
    with urlopen(Request(url,headers={"User-Agent":"TinyAI-Original-VOC2007-INT8/1"}),timeout=70) as stream:
        payload=stream.read(size_limit+1)
    if not payload or len(payload)>size_limit:raise ValueError(f"unapproved original source bytes: {url}")
    return payload


class Images(HTMLParser):
    def __init__(self):super().__init__();self.urls=[]
    def handle_starttag(self,tag,attrs):
        if tag.lower()!="img":return
        kv=dict(attrs);src=kv.get("src")
        if src:self.urls.append(urljoin(VOC,src))


def image_pairs():
    original_html=download(VOC,1_000_000)
    p=Images();p.feed(original_html.decode("latin1"))
    # Official VOC2007 segmented examples page is a table with repeating
    # input, OBJECT segmentation, CLASS segmentation triplets.
    if len(p.urls)<6 or len(p.urls)%3!=0:
        raise ValueError(f"VOC example triplets not identified: {len(p.urls)} image tags")
    pairs=[]
    for offset in range(0,min(len(p.urls),24),3):
        urls=p.urls[offset:offset+3]
        if any(urlparse(url).netloc!=urlparse(VOC).netloc for url in urls):
            raise ValueError("VOC image origin mismatch")
        try:
            original=download(urls[0]);mask=download(urls[2])
            image=Image.open(io.BytesIO(original)).convert("RGB")
            truth=Image.open(io.BytesIO(mask))
            if image.size!=truth.size:
                raise ValueError("VOC input/mask sizes disagree")
            # Original PASCAL mask values in P mode: 0 background, 1..20
            # class, 255 void. No RGB->labels guessing allowed.
            if truth.mode not in ("P","L"):
                raise ValueError(f"VOC original mask not indexed: {truth.mode}")
            labels=np.asarray(truth,dtype=np.uint8)
            valid=(labels!=255)
            if np.count_nonzero(valid)<1000 or not np.any((labels>=1)&(labels<=20)):
                raise ValueError("VOC example lacks usable original foreground labels")
            pairs.append((image,truth,{
              "input_url":urls[0],"mask_url":urls[2],
              "input_sha256":hashlib.sha256(original).hexdigest(),
              "mask_sha256":hashlib.sha256(mask).hexdigest(),
              "classes":np.unique(labels[valid]).tolist()
            }))
        except Exception as e:
            # Individual provider thumbnails may lack raw class labels.
            print(json.dumps({"voc_pair":offset//3,"provider_error":str(e)}),flush=True)
    if len(pairs)<2:raise ValueError(f"Fewer than 2 real annotated publisher VOC examples: {len(pairs)}")
    return pairs[:4],hashlib.sha256(original_html).hexdigest(),len(p.urls)


def evaluate(output):
    info=HfApi().model_info(REPO)
    revision=info.sha
    if not isinstance(revision,str) or len(revision)!=40:raise ValueError("cannot pin NXP model source")
    available=HfApi().list_repo_files(REPO,revision=revision)
    if MODEL in available:
        model=Path(hf_hub_download(REPO,MODEL,revision=revision)).read_bytes()
        model_source="NXP original packaged model"
    else:
        # NXP documents that recipe.sh fetches this *exact* TensorFlow Hub
        # publisher original rather than storing binary in the HF repo.
        model=download(TFHUB,10_000_000)
        model_source="TF Hub original checkpoint declared in NXP recipe"
    if not 0<len(model)<LIMIT:raise ValueError(f"Deeplab original over cap: {len(model)}")
    original,manifest_sha,visible_images=image_pairs()
    interpreter=Interpreter(model_content=model,num_threads=2)
    interpreter.allocate_tensors()
    inp=interpreter.get_input_details()[0]
    out=interpreter.get_output_details()[0]
    shape=tuple(inp["shape"])
    if shape!=(1,513,513,3) or out["shape"][-1]!=21:
        raise ValueError(f"unexpected original TFLite segmentation interface {shape} {out['shape']}")
    if not any(t["dtype"]==np.int8 for t in interpreter.get_tensor_details()):
        raise ValueError("checkpoint not true internally INT8")
    measured=[]
    for img,mask,proof in original:
        original_rgb=np.asarray(img.resize((513,513),Image.Resampling.BILINEAR),dtype=np.float32)
        normalized=original_rgb/127.5-1.0
        if inp["dtype"] in (np.int8,np.uint8):
            scale,z=inp["quantization"]
            if scale<=0:raise ValueError("quantized input no calibration")
            low,high=(-128,127) if inp["dtype"]==np.int8 else (0,255)
            tensor=np.clip(np.round(normalized/scale+z),low,high).astype(inp["dtype"])
        elif inp["dtype"]==np.float32:
            tensor=normalized.astype(np.float32)
        else:raise ValueError(f"unknown model input dtype {inp['dtype']}")
        interpreter.set_tensor(inp["index"],tensor[None])
        interpreter.invoke()
        logits=interpreter.get_tensor(out["index"])
        if logits.shape!=(1,513,513,21):raise ValueError("unexpected pixel class order")
        predicted=np.argmax(logits[0],axis=-1).astype(np.uint8)
        label=np.asarray(mask.resize((513,513),Image.Resampling.NEAREST),dtype=np.uint8)
        keep=label!=255
        classes=np.unique(label[keep]).tolist()
        inter={};iou=[]
        for c in classes:
            source=np.logical_and(keep,label==c)
            estimated=np.logical_and(keep,predicted==c)
            intersection=np.count_nonzero(source&estimated)
            union=np.count_nonzero(source|estimated)
            if union:
                value=intersection/union
                inter[str(c)]=round(float(value),6)
                iou.append(float(value))
        foreground_iou=[inter[str(c)] for c in classes if c!=0 and str(c) in inter]
        if not foreground_iou:raise ValueError("no VOC annotated foreground")
        measured.append({**proof,"class_iou":inter,"foreground_mean_iou":round(float(np.mean(foreground_iou)),6),
                         "mean_iou":round(float(np.mean(iou)),6),
                         "nonbackground_predicted_pixels":int(np.count_nonzero(predicted))})
    fg=float(np.mean([x["foreground_mean_iou"] for x in measured]))
    # Scoped minimum on 2+ genuine official VOC segmentation labels.
    gate=len(measured)>=2 and fg>=.25
    report={
      "id":"TAI-044","source_repo":REPO,"hf_revision":revision,
      "actual_binary_source":model_source,"source_url":TFHUB if model_source.startswith("TF Hub") else REPO,
      "model_sha256":hashlib.sha256(model).hexdigest(),"model_bytes":len(model),
      "source_page":VOC,"source_page_sha256":manifest_sha,
      "source_page_img_count":visible_images,
      "source_annotated_image_mask_pairs":len(measured),
      "segmentation_scope":"Official PASCAL VOC2007 example palette class masks, 21 classes, labeled IoU",
      "input_dtype":str(inp["dtype"]),"output_dtype":str(out["dtype"]),
      "foreground_mean_iou":round(fg,6),"quality_gate_pass":bool(gate),
      "actual_original_cpu_inference":True,"tests":measured,
      "promotion_authorized":False,
      "limits":"Only two-four public VOC examples, not VOC full validation mIoU; I/O INT8 state verified by actual dtype, no Android/rights clearance"
    }
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:report[k] for k in ("id","hf_revision","model_bytes","model_sha256","source_page_sha256","source_annotated_image_mask_pairs","foreground_mean_iou","quality_gate_pass","tests")},sort_keys=True))
    if not gate:raise ValueError("original VOC segmented ground truth IoU < 0.25; remain E0")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    evaluate(parser.parse_args().output)

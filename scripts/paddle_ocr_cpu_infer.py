#!/usr/bin/env python3
"""Run real CPU Paddle 3.0 inference with pinned PP-OCRv4 archival weights.

This proves predictor graph viability on actual generated text pixels.
It does NOT prove OCR transcription accuracy, commercial rights or Android.
The full model pack must remain strictly below 10,000,000 bytes.
"""
import argparse
import hashlib
import io
import json
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from scripts.paddle_ocr_pack_probe import URLS,EN_DICT_URL,MAX_TRANSPORT,fetch,inspect_archive
from scripts.validate_registry import ROOT,MAX_BYTES

CASES={
    "TAI-027":{"expected_unpacked":4923617,"input_h":640,"input_w":640},
    "TAI-037":{"expected_unpacked":7826541,"input_h":48,"input_w":320},
}

def read_verified_model(model_id):
    model=next(m for m in json.loads((ROOT/"registry/MODELS.json").read_text())["models"] if m["id"]==model_id)
    archive=fetch(URLS[model_id],MAX_TRANSPORT)
    digest=hashlib.sha256(archive).hexdigest()
    if digest!=model["source_sha256"]:
        raise ValueError(f"{model_id} archive source checksum changed")
    archive_files=inspect_archive(archive)
    if sum(f["bytes"] for f in archive_files)+(190 if model_id=="TAI-037" else 0)!=CASES[model_id]["expected_unpacked"]:
        raise ValueError(f"{model_id} complete unpacked model size changed")
    dictionary=None
    if model_id=="TAI-037":
        dictionary=fetch(EN_DICT_URL,50000)
        expected=model["source_assets"][1]["sha256"]
        if hashlib.sha256(dictionary).hexdigest()!=expected:
            raise ValueError("pinned English dictionary checksum changed")
    return archive,archive_files,dictionary

def guarded_extract(data,members,folder):
    root=Path(folder).resolve()
    selected={x["path"] for x in members}
    with tarfile.open(fileobj=io.BytesIO(data),mode="r:*") as archive:
        for info in archive.getmembers():
            if info.isdir():continue
            if info.name not in selected or not info.isfile():
                raise ValueError("archive changed after inspection")
            parts=tuple(x for x in PurePosixPath(info.name).parts if x!=".")
            target=root.joinpath(*parts)
            if not target.resolve().is_relative_to(root):
                raise ValueError("archive escapes staging")
            target.parent.mkdir(parents=True,exist_ok=True)
            datafile=archive.extractfile(info)
            if datafile is None:
                raise ValueError("unexpected missing source TAR member")
            payload=datafile.read(info.size+1)
            if len(payload)!=info.size:
                raise ValueError("incomplete original source file")
            target.write_bytes(payload)
    model_files=list(root.rglob("inference.json"))
    params_files=list(root.rglob("inference.pdiparams"))
    if len(model_files)!=1 or len(params_files)!=1:
        raise ValueError("expected one Paddle3 JSON model and one parameter file")
    return model_files[0],params_files[0]

def create_text_image(model_id):
    from PIL import Image,ImageDraw,ImageFont
    import numpy as np
    spec=CASES[model_id]
    w,h=spec["input_w"],spec["input_h"]
    image=Image.new("RGB",(w,h),"white")
    draw=ImageDraw.Draw(image)
    text="HELLO 123" if model_id=="TAI-037" else "TINYAI OCR 2026"
    font=ImageFont.load_default(size=24 if h>100 else 18)
    draw.text((int(w*0.08),int(h*0.40)),text,font=font,fill="black")
    pixels=np.asarray(image,dtype=np.float32)
    # Official PaddleOCR inferences expect a BGR normalized CHW image.
    bgr=pixels[:,:,::-1]
    chw=(bgr/255.0-0.5)/0.5
    return np.ascontiguousarray(chw.transpose(2,0,1)[None,:,:,:],dtype=np.float32),text

def perform_cpu_inference(model_id,model_file,params_file):
    import numpy as np
    import paddle
    config=paddle.inference.Config(str(model_file),str(params_file))
    config.disable_gpu()
    # Inference files are Paddle 3 PIR JSON. The legacy memory_optim pass
    # is not registered for this predictor, so use the new IR explicitly.
    config.enable_new_ir(True)
    config.switch_ir_optim(False)
    config.disable_glog_info()
    config.set_cpu_math_library_num_threads(1)
    predictor=paddle.inference.create_predictor(config)
    in_names=predictor.get_input_names()
    if len(in_names)!=1:
        raise ValueError(f"unrecognized predictor input contract: {in_names}")
    sample,visible_text=create_text_image(model_id)
    input_handle=predictor.get_input_handle(in_names[0])
    input_handle.reshape(sample.shape)
    input_handle.copy_from_cpu(sample)
    predictor.run()
    output=[]
    for name in predictor.get_output_names():
        tensor=np.asarray(predictor.get_output_handle(name).copy_to_cpu())
        if not tensor.size or not np.isfinite(tensor).all():
            raise ValueError("unusable OCR model output: empty/non-finite")
        output.append({"name":name,"shape":list(tensor.shape),
                       "min":round(float(tensor.min()),5),
                       "max":round(float(tensor.max()),5),
                       "mean":round(float(tensor.mean()),5)})
    if not output:
        raise ValueError("predictor produced no tensors")
    return {"model_id":model_id,"input_name":in_names[0],
            "input_shape":list(sample.shape),"input_dtype":"float32",
            "image_text_present":visible_text,"output":output,
            "paddle_version":paddle.__version__,
            "result":"PADDLE3_CPU_OCR_GRAPH_ON_REAL_TEXT_PIXELS_PASS",
            "text_transcription_quality_tested":False,
            "ctc_or_db_postprocessing_tested":False,
            "android_tested":False}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id",required=True,choices=list(CASES))
    args=parser.parse_args()
    archive,files,dictionary=read_verified_model(args.model_id)
    print("PADDLE_SOURCE_PACK_PINNED "+json.dumps({
        "id":args.model_id,"archive_sha256":hashlib.sha256(archive).hexdigest(),
        "archive_bytes":len(archive),
        "unpacked_bytes":sum(x["bytes"] for x in files)+(len(dictionary) if dictionary else 0),
        "source_upstream_rights":"not cleared"
    },sort_keys=True),flush=True)
    with tempfile.TemporaryDirectory(prefix="tinyai-paddle-infer-") as tmp:
        model,params=guarded_extract(archive,files,tmp)
        result=perform_cpu_inference(args.model_id,model,params)
    print("PADDLE_CPU_INFERENCE "+json.dumps(result,sort_keys=True),flush=True)

if __name__=="__main__":
    main()

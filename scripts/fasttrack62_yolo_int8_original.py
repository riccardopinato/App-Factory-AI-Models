#!/usr/bin/env python3
"""Real original-source Ultralytics YOLO Nano INT8 source export & COCO holdout.

Two model-specific isolated GitHub Actions jobs. Calibration is restricted to
COCO8 train images, evaluation is original COCO8 validation images. No E3
automatic promotion, original weights commercial AGPL/Enterprise rights HOLD.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

TARGETS={"TAI-010":"yolo11n.pt","TAI-014":"yolov8n.pt"}
BYTES_EXCLUSIVE=10_000_000


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk:=stream.read(1<<20):digest.update(chunk)
    return digest.hexdigest()


def run(model_id,out):
    import ultralytics
    import numpy as np
    from ultralytics import YOLO
    from tflite_runtime.interpreter import Interpreter

    publisher_name=TARGETS[model_id]
    model=YOLO(publisher_name)
    source=Path(publisher_name)
    if not source.is_file():
        raise ValueError(f"official Ultralytics original weights not fetched: {source}")
    source_sha=sha(source)
    source_bytes=source.stat().st_size
    # The publisher COCO8 official YAML has four TRAIN and four VAL images.
    # Quantization calibration uses train only. Original VAL is never used for PTQ.
    exported=model.export(format="tflite",int8=True,data="coco8.yaml",
                          split="train",imgsz=320,batch=1,device="cpu")
    path=Path(exported)
    if path.is_dir():
        files=list(path.rglob("*full_integer_quant.tflite"))
        if len(files)!=1:raise ValueError(f"expected exactly one original YOLO INT8 model in {path}, got {files}")
        path=files[0]
    if not path.is_file() or path.suffix!=".tflite":
        raise ValueError(f"original LiteRT INT8 export missing: {path}")
    size=path.stat().st_size
    if not 0<size<BYTES_EXCLUSIVE:raise ValueError(f"model pack exceeds 10MB: {size}")
    digest=sha(path)
    interpreter=Interpreter(model_path=str(path),num_threads=2)
    interpreter.allocate_tensors()
    inputs=interpreter.get_input_details()
    outputs=interpreter.get_output_details()
    details=interpreter.get_tensor_details()
    int8_count=sum(t["dtype"] in (np.int8,np.uint8) for t in details)
    if int8_count<12 or not inputs or not outputs:
        raise ValueError(f"not quantized internal INT8 runtime: {int8_count} tensors")
    # Validate direct original model LiteRT graph inference on fully specified
    # original COCO-annotated validation data through Ultralytics runtime.
    detector=YOLO(str(path),task="detect")
    metrics=detector.val(data="coco8.yaml",split="val",imgsz=320,batch=1,
                         device="cpu",verbose=False,plots=False,save_json=False)
    m50=float(metrics.box.map50)
    m=float(metrics.box.map)
    if not math.isfinite(m50) or not math.isfinite(m):
        raise ValueError("invalid real original COCO validation mAP")
    # Strictly laboratory-only acceptance; four labeled original COCO8
    # validation images have no statistical power for general object detection.
    gate=m50>=0.10 and m>=0.03
    report={
       "id":model_id,"official_weights":publisher_name,
       "official_publisher_pytorch_sha256":source_sha,"official_publisher_pytorch_bytes":source_bytes,
       "ultralytics_version":ultralytics.__version__,
       "original_model_checkpoint_sha256":digest,
       "original_litert_checkpoint_bytes":size,
       "original_internal_quantized_tensor_count":int8_count,
       "input_dtype":str(inputs[0]["dtype"]),"output_dtype":str(outputs[0]["dtype"]),
       "quantization":"Publisher YOLO original weights, TensorFlow TFLite static INT8 int8=True",
       "original_calibration":"COCO8 original TRAIN 4 images, imgsz 320",
       "original_quality_holdout":"COCO8 original VAL 4 distinct labeled images, not training or calibration",
       "map50":round(m50,6),"map50_95":round(m,6),
       "quality_gate_pass":bool(gate),
       "source_and_runtime_verified":True,
       "commercial_use_approved":False,"android_device_tested":False,
       "promotion_authorized":False,
       "limits":"Only tiny 4-image COCO8 validation, not COCO benchmark, no Android E4, AGPL/Enterprise rights unresolved, runtime APK cost separate"
    }
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:report[k] for k in (
       "id","ultralytics_version","official_publisher_pytorch_sha256","original_model_checkpoint_sha256",
       "original_litert_checkpoint_bytes","original_internal_quantized_tensor_count",
       "input_dtype","output_dtype","map50","map50_95","quality_gate_pass"
    )},sort_keys=True),flush=True)
    if not gate:
        print(f"{model_id}_HOLD: model exported/ran but COCO8 validation quality below fixed E3 gate",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",choices=TARGETS,required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    run(a.model,a.output)

if __name__=="__main__":
    main()

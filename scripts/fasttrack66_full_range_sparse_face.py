#!/usr/bin/env python3
"""Distinct original Google MediaPipe FULL-range sparse BlazeFace, not TAI-035 short-range.

Run actual MediaPipe Tasks CPU inference on genuine SHA-pinned Google portrait
and genuine NO-face blank. Verify exact source binary, size and model identity.
Do not promote based on short-range model or copied existing E3 fixture alone.
"""
import hashlib,io,json,urllib.request
from pathlib import Path
import numpy as np
from PIL import Image
import mediapipe as mp

SOURCE_URL="https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_full_range_sparse/float16/1/blaze_face_full_range_sparse.tflite"
SOURCE_SHA="2c3728e6da56f21e21a320433396fb06d40d9088f2247c05e5635a688d45dfe1"
SOURCE_BYTES=676746
PORTRAIT_URL="https://storage.googleapis.com/mediapipe-assets/portrait.jpg"
PORTRAIT_SHA="a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e"
SHORT_RANGE_SHA="b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"

def fetch(url,cap,sha):
 with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"AppFactoryTinyAI-FullRange/1"}),timeout=80) as r:
  data=r.read(cap+1)
 if len(data)>cap or not data or hashlib.sha256(data).hexdigest()!=sha:
  raise ValueError(f"Original Google upstream asset changed or unverified: {url}")
 return data

def run():
 model=fetch(SOURCE_URL,2_000_000,SOURCE_SHA)
 portrait=fetch(PORTRAIT_URL,3_000_000,PORTRAIT_SHA)
 if len(model)!=SOURCE_BYTES or SOURCE_SHA==SHORT_RANGE_SHA:
  raise ValueError("Not a distinct exact-source full-range sparse face detector")
 raw=np.ascontiguousarray(np.array(Image.open(io.BytesIO(portrait)).convert("RGB"),dtype=np.uint8))
 if raw.ndim!=3 or raw.shape[2]!=3:raise ValueError("original portrait image invalid")
 white=np.full((256,256,3),255,dtype=np.uint8)
 black=np.zeros((256,256,3),dtype=np.uint8)
 # Whole official Tasks runtime includes correct anchors, NMS and score
 # calibration, not heuristic thresholding on detached tensor bytes.
 options=mp.tasks.vision.FaceDetectorOptions(base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
         running_mode=mp.tasks.vision.RunningMode.IMAGE,min_detection_confidence=0.5)
 with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:
  actual=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=raw))
  blank_white=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=white))
  blank_black=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=black))
 scores=[float(d.categories[0].score) if d.categories else 0 for d in actual.detections]
 positive=len(actual.detections)
 false_white=len(blank_white.detections)
 false_black=len(blank_black.detections)
 gate=(positive==1 and false_white==0 and false_black==0)
 report={"id":"TAI-005","exact_variant":"Google BlazeFace Sparse Full Range float16",
  "original_full_range_model_url":SOURCE_URL,"original_full_range_model_sha256":SOURCE_SHA,
  "original_full_range_model_bytes":len(model),
  "existing_distinct_TAI_035_short_range_sha256":SHORT_RANGE_SHA,
  "original_google_face_portrait_sha256":PORTRAIT_SHA,
  "original_google_portrait_dimensions":list(raw.shape),"positive_faces":positive,
  "positive_face_scores":scores,"negative_white_faces":false_white,
  "negative_black_faces":false_black,"real_original_mediapipe_tasks_CPU_inference":True,
  "source_and_binary_verified":True,"quality_gate_pass":bool(gate),
  "evidence_level_unchanged":"E0","android_device_tested":False,
  "commercial_rights_approved":False,
  "limits":"One official real Google portrait plus synthetic no-face controls; does not validate multi-person scenes, demographic or distance diversity, commercial license, Android or E4/E5"}
 out=Path("build/fasttrack66/full_range_sparse.json");out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps(report,sort_keys=True),flush=True)
 if not gate:print("TAI-005_HOLD: full range original task quality not demonstrated",flush=True)
if __name__=="__main__":run()

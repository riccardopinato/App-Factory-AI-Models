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

SOURCE_URL="https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_full_range/float16/latest/blaze_face_full_range_sparse.tflite"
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
 # MediaPipe Tasks hardcodes short-range anchor count and cannot decode the
 # official full-range sparse graph. The original *legacy* MediaPipe solution
 # selects the package's own full-range sparse checkpoint and official
 # full-range geometry/postprocessing. Do NOT equate this local checkpoint
 # to the downloaded latest GCS asset unless its SHA and bytes actually match.
 bundled=Path(mp.__file__).resolve().parent/"modules/face_detection/face_detection_full_range_sparse.tflite"
 if not bundled.is_file():raise ValueError("mediapipe original full-range wheel checkpoint missing")
 bundled_bytes=bundled.read_bytes()
 bundled_sha=hashlib.sha256(bundled_bytes).hexdigest()
 with mp.solutions.face_detection.FaceDetection(model_selection=1,min_detection_confidence=0.5) as detector:
  actual=detector.process(raw)
  blank_white=detector.process(white)
  blank_black=detector.process(black)
 positives=actual.detections or []
 scores=[float(d.score[0]) for d in positives]
 positive=len(positives)
 false_white=len(blank_white.detections or [])
 false_black=len(blank_black.detections or [])
 gate=positive==1 and false_white==0 and false_black==0 and len(bundled_bytes)<10_000_000 and bundled_sha!=SHORT_RANGE_SHA
 report={"id":"TAI-005","exact_variant":"Google BlazeFace Sparse Full Range float16, MediaPipe official wheel checkpoint",
  "original_full_range_model_url":SOURCE_URL,"external_latest_model_sha256":SOURCE_SHA,
  "external_latest_model_bytes":len(model),
  "executed_original_mediapipe_wheel_checkpoint":str(bundled.relative_to(Path(mp.__file__).resolve().parent)),
  "executed_original_wheel_version":mp.__version__,
  "executed_original_wheel_checkpoint_sha256":bundled_sha,
  "executed_original_wheel_checkpoint_bytes":len(bundled_bytes),
  "executed_checkpoint_matches_latest_GCS":bundled_sha==SOURCE_SHA,
  "existing_distinct_TAI_035_short_range_sha256":SHORT_RANGE_SHA,
  "original_google_face_portrait_sha256":PORTRAIT_SHA,
  "original_google_portrait_dimensions":list(raw.shape),"positive_faces":positive,
  "positive_face_scores":scores,"negative_white_faces":false_white,
  "negative_black_faces":false_black,"real_original_mediapipe_full_range_CPU_inference":True,
  "source_and_binary_verified":True,"quality_gate_pass":bool(gate),
  "evidence_level_unchanged":"E0","android_device_tested":False,
  "commercial_rights_approved":False,
  "limits":"One official real Google portrait plus synthetic no-face controls; bundled full-range model actually executed may differ from the latest Google GCS binary; no multi-person, demographic or distance diversity, commercial license, Android or E4/E5"}
 out=Path("build/fasttrack66/full_range_sparse.json");out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps(report,sort_keys=True),flush=True)
 if not gate:print("TAI-005_HOLD: full range original task quality not demonstrated",flush=True)
if __name__=="__main__":run()

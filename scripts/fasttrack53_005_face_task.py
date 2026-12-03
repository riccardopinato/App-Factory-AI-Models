#!/usr/bin/env python3
"""TAI-005: run complete Google MediaPipe Tasks postprocessing, do not duplicate TAI-035 grade."""
import hashlib,io,json,urllib.request
from pathlib import Path
import numpy as np
from PIL import Image
import mediapipe as mp
MODEL_URL="https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
MODEL_SHA="b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"
PHOTO_URL="https://storage.googleapis.com/mediapipe-assets/portrait.jpg"
PHOTO_SHA="a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e"
def get(url,cap,sha):
 with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"FastTrack53/1.0"}),timeout=90) as r:
  data=r.read(cap+1)
 if len(data)>cap or hashlib.sha256(data).hexdigest()!=sha:raise ValueError("publisher model/photo source drift")
 return data
def main():
 model=get(MODEL_URL,500000,MODEL_SHA);photo=get(PHOTO_URL,1000000,PHOTO_SHA)
 image=np.ascontiguousarray(np.array(Image.open(io.BytesIO(photo)).convert("RGB"),dtype=np.uint8))
 config=mp.tasks.vision.FaceDetectorOptions(base_options=mp.tasks.BaseOptions(model_asset_buffer=model))
 with mp.tasks.vision.FaceDetector.create_from_options(config) as det:
  positive=det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=image))
  blank=np.full((256,256,3),255,dtype=np.uint8)
  negative=det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=blank))
 faces=len(positive.detections);blanks=len(negative.detections)
 if faces<1 or blanks:raise AssertionError("complete original Task face detector failed controls")
 result={"model_id":"TAI-005","model_bytes":len(model),"model_sha256":MODEL_SHA,"real_faces":faces,"blank_faces":blanks,
 "runtime":"MediaPipe FaceDetector full Tasks CPU with original Google postprocessing",
 "kind":"generic family duplicates the concrete TAI-035 exact model; DO NOT double count certified distinct model",
 "evidence_level_unchanged":"E0","device_tested":False,"commercial_release_approved":False}
 out=Path("build/fasttrack53-005.json");out.parent.mkdir(exist_ok=True)
 out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
 print(json.dumps(result,sort_keys=True))
if __name__=="__main__":main()

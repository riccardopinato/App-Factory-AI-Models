#!/usr/bin/env python3
"""Hand Landmarker official FP16 bundle integrity + MediaPipe Task API smoke.

No camera frames or true gesture quality test: white image must contain zero
hands, showing the official bundle and full task runtime can execute.
Versioned publisher URL is restricted to Google-owned MediaPipe storage.
"""
import argparse
import hashlib
import io
import json
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from scripts.validate_registry import MAX_BYTES,ROOT

MODEL_ID="TAI-015"
SOURCE="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

def load(expected_sha256=None):
    if expected_sha256 and (len(expected_sha256)!=64 or any(c not in "0123456789abcdef" for c in expected_sha256)):
        raise ValueError("invalid expected sha256")
    with urllib.request.urlopen(urllib.request.Request(SOURCE,headers={"User-Agent":"AppFactoryTinyAI-HandVerify/1.0"}),timeout=50) as response:
        if response.geturl()!=SOURCE:
            raise ValueError("source URL changed or redirected")
        payload=response.read(MAX_BYTES+1)
    if not payload or len(payload)>=MAX_BYTES:
        raise ValueError("the complete hand landmarker pack exceeds strict 10MB")
    sha=hashlib.sha256(payload).hexdigest()
    if expected_sha256 and sha!=expected_sha256:
        raise ValueError("official hand task SHA256 unexpectedly changed")
    if not zipfile.is_zipfile(io.BytesIO(payload)):
        raise ValueError("bundle does not contain expected Task ZIP")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members=[n for n in archive.namelist() if not n.endswith("/")]
        if not members or len(members)>16:
            raise ValueError("unrecognized task bundle structure")
        if any(n.startswith("/") or ".." in Path(n).parts or "\\" in n for n in members):
            raise ValueError("unsafe archive entry")
        sizes=[(m.filename,m.file_size) for m in archive.infolist() if not m.is_dir()]
        if any(n>MAX_BYTES for _,n in sizes):
            raise ValueError("unexpected oversized task asset")
    return payload,sha,sizes

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--observe-unpinned",action="store_true")
    args=parser.parse_args()
    if not args.expected_sha256 and not args.observe_unpinned:
        parser.error("trusted SHA-256 or --observe-unpinned is mandatory")
    entries=json.loads((ROOT/"registry/MODELS.json").read_text())["models"]
    entry=next(x for x in entries if x["id"]==MODEL_ID)
    if entry["source_artifact_url"] != SOURCE:
        raise ValueError("canonical source does not match allowlist")
    payload,sha,sizes=load(args.expected_sha256)
    print(json.dumps({"stage":"source_pack_verified" if args.expected_sha256 else "source_pack_discovery",
                      "model_id":MODEL_ID,"total_bytes":len(payload),"sha256":sha,
                      "members":[{"path":p,"decompressed_bytes":n} for p,n in sizes]}),flush=True)
    import mediapipe as mp
    import numpy as np
    with tempfile.TemporaryDirectory(prefix="hand-landmarker-") as tmp:
        path=Path(tmp)/"hand_landmarker.task"
        path.write_bytes(payload)
        options=mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=2,
        )
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            white=np.full((256,256,3),255,dtype=np.uint8)
            image=mp.Image(image_format=mp.ImageFormat.SRGB,data=white)
            result=detector.detect(image)
            if result.hand_landmarks:
                raise ValueError("unexpected detection on synthetic plain white image")
    print(json.dumps({
        "result":"PINNED_TASK_BLANK_IMAGE_RUNTIME_PASS" if args.expected_sha256 else "DISCOVERY_TASK_BLANK_IMAGE_RUNTIME_PASS",
        "model_id":MODEL_ID,"sha256":sha,"total_bytes":len(payload),
        "test":"MediaPipe Python tasks hand landmarker, blank white 256x256 image gives 0 detected hands",
        "real_hand_quality_tested":False,"android_tested":False,"rights_cleared":False
    },sort_keys=True),flush=True)

if __name__=="__main__":
    main()

#!/usr/bin/env python3
"""FastTrack49: independently measure three original MediaPipe E3 models.

One model per isolated CI job. Three source-locked distinct scenes (portrait,
hands and synthetic blank). No accuracy or E4 promotion from these observations.
"""
import argparse
import hashlib
import io
import json
import urllib.request

SOURCES = {
 "TAI-015": ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
             "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",7819105),
 "TAI-035": ("https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
             "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",229746),
 "TAI-043": ("https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
             "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b",249537),
}
FIXTURES={
 "portrait": ("https://storage.googleapis.com/mediapipe-assets/portrait.jpg",
    "a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e"),
 "hands": ("https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg",
    "70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12"),
}


def source(url,sha,limit):
    if url not in [x[0] for x in SOURCES.values()] + [x[0] for x in FIXTURES.values()]:
        raise ValueError("unapproved source")
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"FastTrack49-Vision/1.0"}),timeout=65) as r:
        if r.geturl()!=url: raise ValueError("unapproved redirect")
        data=r.read(limit+1)
    if not data or len(data)>limit or hashlib.sha256(data).hexdigest()!=sha:
        raise ValueError("source size/sha drift")
    return data


def main():
    import mediapipe as mp
    import numpy as np
    from PIL import Image
    p=argparse.ArgumentParser()
    p.add_argument("--model-id",required=True,choices=sorted(SOURCES))
    a=p.parse_args()
    url,sha,size=SOURCES[a.model_id]
    model=source(url,sha,9999999)
    if len(model)!=size: raise ValueError("model bytes drift")
    if a.model_id=="TAI-015":
        option=mp.tasks.vision.HandLandmarkerOptions(
           base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
           running_mode=mp.tasks.vision.RunningMode.IMAGE,num_hands=2)
        task=mp.tasks.vision.HandLandmarker.create_from_options(option)
    elif a.model_id=="TAI-035":
        option=mp.tasks.vision.FaceDetectorOptions(
           base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
           running_mode=mp.tasks.vision.RunningMode.IMAGE)
        task=mp.tasks.vision.FaceDetector.create_from_options(option)
    else:
        option=mp.tasks.vision.ImageSegmenterOptions(
           base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
           running_mode=mp.tasks.vision.RunningMode.IMAGE,
           output_confidence_masks=True,output_category_mask=False)
        task=mp.tasks.vision.ImageSegmenter.create_from_options(option)
    observations=[]
    with task as model_task:
        scenes=[]
        for tag,(url,digest) in FIXTURES.items():
            raw=source(url,digest,3000000)
            rgb=np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"),dtype=np.uint8)
            scenes.append((tag,rgb))
        scenes.append(("blank",np.full((384,384,3),255,dtype=np.uint8)))
        for tag,rgb in scenes:
            photo=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb))
            result=model_task.segment(photo) if a.model_id=="TAI-043" else model_task.detect(photo)
            item={"scene":tag,"shape":list(rgb.shape),"image_source_hash":FIXTURES[tag][1] if tag in FIXTURES else "generated_white"}
            if a.model_id=="TAI-043":
                if not result.confidence_masks: raise AssertionError("no mask output")
                values=np.asarray(result.confidence_masks[-1].numpy_view(),dtype=np.float32)
                if values.ndim!=2 or not np.isfinite(values).all(): raise AssertionError("bad mask")
                item["foreground_ratio_over_half"]=round(float((values>0.5).mean()),6)
                item["mask_min"]=round(float(values.min()),6)
                item["mask_max"]=round(float(values.max()),6)
            elif a.model_id=="TAI-035":
                item["faces"]=len(result.detections)
                item["scores"]=[round(float(d.categories[0].score),5) for d in result.detections]
            else:
                item["hands"]=len(result.hand_landmarks)
                item["landmarks_per_hand"]=[len(x) for x in result.hand_landmarks]
                if any(n!=21 for n in item["landmarks_per_hand"]): raise AssertionError("invalid hand landmarks")
            observations.append(item)
    blank=observations[-1]
    if a.model_id=="TAI-043":
        if blank["foreground_ratio_over_half"]>0.01:
            raise AssertionError("foreground detected on plain white negative")
        if observations[0]["foreground_ratio_over_half"]<0.05:
            raise AssertionError("no plausible portrait segmentation")
    elif a.model_id=="TAI-035":
        if blank["faces"]!=0 or observations[0]["faces"]<1:
            raise AssertionError("face detection positive/blank negative failed")
    else:
        if blank["hands"]!=0 or observations[1]["hands"]<1:
            raise AssertionError("hand detection positive/blank negative failed")
    print(json.dumps({"model_id":a.model_id,"model_bytes":len(model),
        "model_sha256":sha,"runtime":"MediaPipe Tasks CPU Linux 0.10.21",
        "scenes":observations,"scope":"two SHA256 verified real photos plus one synthetic white negative; no ground-truth IoU/mAP or Android",
        "quality_certified_generally":False,"android_e4":False,"commercial_release":False},
        sort_keys=True),flush=True)
    print("FASTTRACK49_3SCENE_ORIGINAL_MODEL_REAL_INFERENCE_PASS",flush=True)


if __name__=="__main__":
    main()

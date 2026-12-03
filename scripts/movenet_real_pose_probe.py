#!/usr/bin/env python3
"""MoveNet Lightning INT8: actual published fitness photograph + mirror and blank.

Discovery first; pin fixture SHA after observing CI. Geometric plausibility and
flip consistency are not equivalent to ground-truth COCO mAP.
"""
import hashlib
import io
import json
import urllib.request
from urllib.parse import urlparse

MODEL_URL="https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/tflite/int8/4?lite-format=tflite"
MODEL_SHA="cd7cc22fa946e5d146a7b98d496853e1923e22828d3972d579973f27f91bb105"
MODEL_BYTES=2894840
# Exact example photo URL in the original TensorFlow MoveNet tutorial.
PERSON_URL="https://images.pexels.com/photos/4384679/pexels-photo-4384679.jpeg"
PERSON_SHA="4dbdf2f342597a2415c96e82052217e083e61d72500c711b2cd0eebaeb8a58c6"
PERSON_BYTES=725960


def fetch(url,cap):
    if url not in (MODEL_URL,PERSON_URL):
        raise ValueError("unapproved remote test asset")
    req=urllib.request.Request(url,headers={"User-Agent":"AppFactoryTinyAI-Wave3/1.0"})
    with urllib.request.urlopen(req,timeout=80) as f:
        target=f.geturl()
        if url==PERSON_URL and (urlparse(target).scheme!="https" or urlparse(target).hostname!="images.pexels.com"):
            raise ValueError("unexpected photo redirect")
        if url==MODEL_URL and urlparse(target).hostname not in ("tfhub.dev","storage.googleapis.com"):
            raise ValueError("unexpected model publisher")
        data=f.read(cap+1)
    if not data or len(data)>cap:
        raise ValueError("empty or oversized original source")
    return data


def prepare(img):
    import cv2
    import numpy as np
    # Reproduce TensorFlow's expand_dims+resize_with_pad center padding.
    h,w=img.shape[:2]
    ratio=min(192/h,192/w)
    rh=max(1,int(round(h*ratio)))
    rw=max(1,int(round(w*ratio)))
    scaled=cv2.resize(img,(rw,rh),interpolation=cv2.INTER_LINEAR)
    out=np.zeros((192,192,3),dtype=np.uint8)
    y=(192-rh)//2; x=(192-rw)//2
    out[y:y+rh,x:x+rw]=scaled
    return out


def main():
    import cv2
    import numpy as np
    import tflite_runtime.interpreter as tflite
    model=fetch(MODEL_URL,9_999_999)
    if len(model)!=MODEL_BYTES or hashlib.sha256(model).hexdigest()!=MODEL_SHA:
        raise ValueError("model SHA/size drift")
    photo=fetch(PERSON_URL,4_000_000)
    photo_sha=hashlib.sha256(photo).hexdigest()
    if photo_sha!=PERSON_SHA or len(photo)!=PERSON_BYTES:
        raise ValueError("source fitness photo SHA or bytes changed")
    raw=cv2.imdecode(np.frombuffer(photo,dtype=np.uint8),cv2.IMREAD_COLOR)
    if raw is None or min(raw.shape[:2])<180:
        raise ValueError("original photo decoding failed")
    rgb=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
    interpreter=tflite.Interpreter(model_content=model,num_threads=2)
    interpreter.allocate_tensors()
    inp=interpreter.get_input_details()[0]
    out=interpreter.get_output_details()[0]
    if inp["shape"].tolist()!=[1,192,192,3] or inp["dtype"]!=np.uint8:
        raise ValueError("unexpected INT8 MoveNet I/O")
    def infer(frame):
        interpreter.set_tensor(inp["index"],prepare(frame)[None,...])
        interpreter.invoke()
        v=interpreter.get_tensor(out["index"])
        if list(v.shape)!=[1,1,17,3] or not np.isfinite(v).all():
            raise ValueError("invalid pose output")
        if (v<0).any() or (v>1.001).any():
            raise ValueError("normalized coordinates/confidence out of range")
        return v.reshape(17,3)
    yes=infer(rgb)
    mirrored=infer(np.ascontiguousarray(rgb[:,::-1,:]))
    blank=infer(np.full_like(rgb,255,dtype=np.uint8))
    # Index pairs used for flip-based keypoint behavior observation.
    pairs=[(1,2),(3,4),(5,6),(7,8),(9,10),(11,12),(13,14),(15,16)]
    consistent=[]
    for l,r in pairs:
        if min(yes[l,2],yes[r,2],mirrored[l,2],mirrored[r,2])>=0.25:
            # Expected x of l after flip ~ 1 - original x of r
            consistent.append(float(abs(yes[l,1]-(1-mirrored[r,1]))))
            consistent.append(float(abs(yes[r,1]-(1-mirrored[l,1]))))
    report={"model_id":"TAI-047","model_bytes":len(model),"model_sha256":MODEL_SHA,
       "original_person_url":PERSON_URL,"original_person_bytes":len(photo),
       "original_person_sha256":photo_sha,"original_person_shape":list(rgb.shape),
       "fixture_locked":PERSON_SHA is not None,
       "person_high_confidence_0_3":int(np.count_nonzero(yes[:,2]>=0.3)),
       "person_high_confidence_0_5":int(np.count_nonzero(yes[:,2]>=0.5)),
       "blank_high_confidence_0_5":int(np.count_nonzero(blank[:,2]>=0.5)),
       "person_scores":[round(float(v),3) for v in yes[:,2]],
       "person_pose":[[round(float(z),4) for z in v] for v in yes],
       "blank_scores":[round(float(v),3) for v in blank[:,2]],
       "mirror_max_x_deviation":max(consistent) if consistent else None,
       "mirror_compared_points":len(consistent),
       "scope":"original TF tutorial fitness photo, mirror and synthetic blank; 17 actual model keypoints, no annotated reference coordinates or mAP",
       "android_tested":False,"commercial_release_reviewed":False}
    print(json.dumps(report,sort_keys=True),flush=True)
    if np.count_nonzero(yes[:,2]>=0.3)<15:
        raise AssertionError("real person fixture produces too few confident points")
    if np.count_nonzero(blank[:,2]>=0.5)!=0:
        raise AssertionError("blank must have no confident pose points")
    if len(consistent)<10 or max(consistent)>0.08:
        raise AssertionError("mirror keypoint consistency regression")
    for shoulder,hip,ankle in ((5,11,15),(6,12,16)):
        if not (yes[shoulder,0]<yes[hip,0]<yes[ankle,0]):
            raise AssertionError("physically implausible shoulder-hip-ankle ordering")
    print("MOVENET_REAL_POSE_DISCOVERY_PASS_PIN_FIXTURE_BEFORE_E3" if PERSON_SHA is None else "MOVENET_SOURCE_LOCKED_REAL_POSE_PASS",flush=True)


if __name__=="__main__":
    main()

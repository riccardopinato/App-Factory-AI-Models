#!/usr/bin/env python3
"""FastTrack 4.9 REAL independent-photo benchmark: 2 pinned photos x 3 crops.

Results are descriptive. A worse-than-bicubic result is recorded, never hidden.
One cropped validation corpus is NOT a general quality or Android certification.
"""
import argparse
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

from scripts.superres_real_image_probe import (EXPECTED_MODEL_BYTES,
    EXPECTED_MODEL_SHA, MODELS, ssim_score)

FIXTURES = {
    "google_portrait": (
        "https://storage.googleapis.com/mediapipe-assets/portrait.jpg",
        "a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e"),
    "google_hands": (
        "https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg",
        "70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12"),
}


def original(url, digest, cap):
    allowed={value[0] for value in FIXTURES.values()}
    if url not in allowed and not any(
       url == f"https://raw.githubusercontent.com/{owner}/{repo}/{commit}/{path}"
       for _,owner,repo,commit,path in MODELS.values()):
        raise ValueError("unapproved official source")
    with urllib.request.urlopen(urllib.request.Request(
          url,headers={"User-Agent":"AppFactoryTinyAI-FastTrack49/1.0"}),timeout=65) as resp:
        if resp.geturl()!=url:
            raise ValueError("unexpected source redirect")
        payload=resp.read(cap+1)
    if not payload or len(payload)>cap or hashlib.sha256(payload).hexdigest()!=digest:
        raise ValueError("original source not pinned or exceeds cap")
    return payload


def cases(rgb):
    h,w=rgb.shape[:2]
    if min(h,w)<384:
        raise ValueError("image too small for 384 crop")
    for title,yy,xx in (
        ("top_left",0,0),
        ("center",(h-384)//2,(w-384)//2),
        ("bottom_right",h-384,w-384)):
        yield title,rgb[yy:yy+384,xx:xx+384].copy()


def benchmark(model_id):
    import cv2
    import numpy as np
    algorithm,owner,repo,rev,path=MODELS[model_id]
    model_url=f"https://raw.githubusercontent.com/{owner}/{repo}/{rev}/{path}"
    model=original(model_url,EXPECTED_MODEL_SHA[model_id],9_999_999)
    if len(model)!=EXPECTED_MODEL_BYTES[model_id]:
        raise ValueError("model byte count mismatch")
    with tempfile.TemporaryDirectory() as work:
        model_path=Path(work)/"locked.pb"
        model_path.write_bytes(model)
        net=cv2.dnn_superres.DnnSuperResImpl_create()
        net.readModel(str(model_path))
        net.setModel(algorithm,3)
        rows=[]
        for fixture,(url,sha) in FIXTURES.items():
            raw=original(url,sha,3_000_000)
            source=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
            if source is None or min(source.shape[:2])<384:
                raise ValueError("source fixture could not be decoded")
            for crop_name,hr in cases(source):
                lr=cv2.resize(hr,(128,128),interpolation=cv2.INTER_AREA)
                base=cv2.resize(lr,(384,384),interpolation=cv2.INTER_CUBIC)
                pred=net.upsample(lr)
                if pred.shape!=hr.shape or pred.dtype!=np.uint8:
                    raise ValueError("invalid learned output")
                baseline_psnr=float(cv2.PSNR(hr,base))
                learned_psnr=float(cv2.PSNR(hr,pred))
                baseline_ssim=ssim_score(hr,base)
                learned_ssim=ssim_score(hr,pred)
                metrics=[baseline_psnr,learned_psnr,baseline_ssim,learned_ssim]
                if not all(np.isfinite(v) for v in metrics):
                    raise ValueError("nonfinite metric")
                rows.append({"fixture":fixture,"crop":crop_name,"image_sha256":sha,
                   "baseline_psnr_db":round(baseline_psnr,5),
                   "learned_psnr_db":round(learned_psnr,5),
                   "gain_psnr_db":round(learned_psnr-baseline_psnr,5),
                   "baseline_ssim":round(baseline_ssim,6),
                   "learned_ssim":round(learned_ssim,6),
                   "gain_ssim":round(learned_ssim-baseline_ssim,6)})
    if len(rows)!=6 or len({x["fixture"] for x in rows})!=2:
        raise AssertionError("independent image cases missing")
    mean_gain_psnr=round(sum(x["gain_psnr_db"] for x in rows)/len(rows),5)
    mean_gain_ssim=round(sum(x["gain_ssim"] for x in rows)/len(rows),6)
    return {"model_id":model_id,"model_sha256":EXPECTED_MODEL_SHA[model_id],
       "original_model_bytes":len(model),"scale":3,
       "independent_original_photos":len(FIXTURES),"crop_cases":len(rows),
       "mean_gain_psnr_db":mean_gain_psnr,"mean_gain_ssim":mean_gain_ssim,
       "psnr_wins":sum(x["gain_psnr_db"]>0 for x in rows),
       "ssim_wins":sum(x["gain_ssim"]>0 for x in rows),
       "samples":rows,
       "scope":"Two SHA-verified independent official photos, three possibly correlated crops each; no Android, held-out metric certainty or commercial rights"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id",required=True,choices=sorted(MODELS))
    args=parser.parse_args()
    result=benchmark(args.model_id)
    print(json.dumps(result,sort_keys=True),flush=True)
    print("FASTTRACK49_2PHOTO_6CROP_REAL_QUALITY_MEASURED_NOT_DEVICE_CERT",flush=True)


if __name__=="__main__":
    main()

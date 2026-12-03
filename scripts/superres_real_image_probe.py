#!/usr/bin/env python3
"""Source-pinned real-image x3 super-resolution comparison with bicubic.

Weights downloaded at immutable commit, no third-party binaries committed.
PSNR/SSIM are fixed-fixture diagnostics, NOT a generalized quality claim.
"""
import argparse
import hashlib
import io
import json
import urllib.request

MODELS = {
    "TAI-045": ("fsrcnn", "Saafke", "FSRCNN_Tensorflow",
                "6a4812c4ef1c4f5947d79beafa32a05a6eb4a94d",
                "models/FSRCNN_x3.pb"),
    "TAI-046": ("espcn", "fannymonori", "TF-ESPCN",
                "5c628eca82028161a53e1265cc3a5b571ab8625f",
                "export/ESPCN_x3.pb"),
}
PORTRAIT_URL = "https://storage.googleapis.com/mediapipe-assets/portrait.jpg"
PORTRAIT_SHA = "a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e"
# Discovery SHA lock is entered after observing source-head CI, not guessed.
EXPECTED_MODEL_SHA = {
    "TAI-045": "efd38655a815908c6c8954db6052f128e76a735f1de657894c477d0dc0b64481",
    "TAI-046": "0e667db7a431d14c32568ed79bf21701a64df8b1d162e48ca1f8800affe2c2b3",
}
EXPECTED_MODEL_BYTES = {"TAI-045": 40093, "TAI-046": 92226}


def download(url, cap):
    if not (url.startswith("https://raw.githubusercontent.com/") or url==PORTRAIT_URL):
        raise ValueError("unapproved download URL")
    request=urllib.request.Request(url,headers={"User-Agent":"AppFactoryTinyAI-Wave3/1.0"})
    with urllib.request.urlopen(request,timeout=60) as stream:
        if stream.geturl()!=url:
            raise ValueError("unexpected source redirect")
        data=stream.read(cap+1)
    if not data or len(data)>cap:
        raise ValueError("missing or oversized asset")
    return data


def ssim_score(a,b):
    import cv2
    import numpy as np
    # Channel-wise 11x11 Gaussian structural similarity, fixed constants for 8-bit.
    x=a.astype(np.float64); y=b.astype(np.float64)
    mux=cv2.GaussianBlur(x,(11,11),1.5)
    muy=cv2.GaussianBlur(y,(11,11),1.5)
    ux2=mux*mux; uy2=muy*muy; uxy=mux*muy
    sigx=cv2.GaussianBlur(x*x,(11,11),1.5)-ux2
    sigy=cv2.GaussianBlur(y*y,(11,11),1.5)-uy2
    sigxy=cv2.GaussianBlur(x*y,(11,11),1.5)-uxy
    out=((2*uxy+6.5025)*(2*sigxy+58.5225))/((ux2+uy2+6.5025)*(sigx+sigy+58.5225))
    return float(np.mean(out))


def main():
    import cv2
    import numpy as np
    p=argparse.ArgumentParser()
    p.add_argument("--model-id",required=True,choices=sorted(MODELS))
    args=p.parse_args()
    algorithm,owner,repo,rev,path=MODELS[args.model_id]
    model_url=f"https://raw.githubusercontent.com/{owner}/{repo}/{rev}/{path}"
    model=download(model_url,9_999_999)
    model_sha=hashlib.sha256(model).hexdigest()
    if EXPECTED_MODEL_SHA[args.model_id] and model_sha!=EXPECTED_MODEL_SHA[args.model_id]:
        raise AssertionError("locked model SHA256 mismatch")
    if EXPECTED_MODEL_BYTES[args.model_id] and len(model)!=EXPECTED_MODEL_BYTES[args.model_id]:
        raise AssertionError("locked model byte count mismatch")
    photo=download(PORTRAIT_URL,3_000_000)
    if hashlib.sha256(photo).hexdigest()!=PORTRAIT_SHA:
        raise ValueError("official portrait fixture SHA256 mismatch")
    decoded=cv2.imdecode(np.frombuffer(photo,dtype=np.uint8),cv2.IMREAD_COLOR)
    if decoded is None or min(decoded.shape[:2])<384:
        raise ValueError("source fixture decode/dimensions invalid")
    H,W=decoded.shape[:2]
    hr=decoded[(H-384)//2:(H+384)//2,(W-384)//2:(W+384)//2].copy()
    lr=cv2.resize(hr,(128,128),interpolation=cv2.INTER_AREA)
    cubic=cv2.resize(lr,(384,384),interpolation=cv2.INTER_CUBIC)
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"source_model.pb"
        path.write_bytes(model)
        superres=cv2.dnn_superres.DnnSuperResImpl_create()
        superres.readModel(str(path))
        superres.setModel(algorithm,3)
        enhanced=superres.upsample(lr)
    if enhanced.shape!=hr.shape or enhanced.dtype!=np.uint8:
        raise AssertionError("unexpected model output geometry or dtype")
    output_delta=float(np.mean(np.abs(enhanced.astype(np.float64)-cubic.astype(np.float64))))
    scores={"bicubic_psnr_db":float(cv2.PSNR(hr,cubic)),
            "learned_psnr_db":float(cv2.PSNR(hr,enhanced)),
            "bicubic_ssim":ssim_score(hr,cubic),
            "learned_ssim":ssim_score(hr,enhanced),
            "learned_vs_bicubic_mae":output_delta}
    if not all(np.isfinite(v) for v in scores.values()) or output_delta<0.05:
        raise AssertionError("no distinguishable learned inference result")
    if scores["learned_psnr_db"] <= scores["bicubic_psnr_db"] + 0.15:
        raise AssertionError("no PSNR gain above fixed bicubic control")
    if scores["learned_ssim"] <= scores["bicubic_ssim"] + 0.001:
        raise AssertionError("no SSIM gain above fixed bicubic control")
    print(json.dumps({"model_id":args.model_id,"algorithm":algorithm,"scale":3,
        "upstream_commit":rev,"model_source_url":model_url,
        "model_sha256":model_sha,"model_bytes":len(model),
        "fixture_sha256":PORTRAIT_SHA,"fixture_source":PORTRAIT_URL,
        "high_res_shape":list(hr.shape),"low_res_shape":list(lr.shape),
        "scores":scores,
        "source_sha_pinned":EXPECTED_MODEL_SHA[args.model_id] is not None,
        "scope":"one real Google portrait center crop /3 downsampling, OpenCV CPU learned vs bicubic; not general quality",
        "mobile_tested":False,"weights_rights_cleared":False},sort_keys=True),flush=True)
    print("SOURCE_IMAGE_SUPERRES_CPU_REAL_INFERENCE_PASS_DISCOVERY_SHA_PIN_REQUIRED" if EXPECTED_MODEL_SHA[args.model_id] is None else "SOURCE_PINNED_SUPERRES_REAL_IMAGE_PASS",flush=True)


if __name__=="__main__":
    main()

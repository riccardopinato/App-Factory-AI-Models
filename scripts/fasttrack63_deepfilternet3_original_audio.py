#!/usr/bin/env python3
"""Publisher original DeepFilterNet3 actual clean-reference speech denoising.

E3 is NOT implied by model download, model execution, or synthetic waveform.
Run full original df.enhance model+libDF DSP on SHA-pinned recorded voices.
"""
import hashlib
import io
import json
import urllib.request
import wave
import zipfile
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scripts.fasttrack49_wake_original_frontend import WAV_BASE,WAV_SHA,fetch

UPSTREAM_COMMIT="d375b2d8309e0935d165700c91da9de862a99c31"
URL=f"https://raw.githubusercontent.com/Rikorose/DeepFilterNet/{UPSTREAM_COMMIT}/models/DeepFilterNet3.zip"
SOURCE_SHA="49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2"
ROOT=Path("build/fasttrack63/TAI-040")
MAX_MODEL_BYTES=10_000_000


def download_and_extract():
    ROOT.mkdir(parents=True,exist_ok=True)
    req=urllib.request.Request(URL,headers={"User-Agent":"AppFactory-TinyAI-DeepFilterNet3-Original/1"})
    with urllib.request.urlopen(req,timeout=90) as stream:
        body=stream.read(35_000_001)
    if not body or len(body)>35_000_000 or hashlib.sha256(body).hexdigest()!=SOURCE_SHA:
        raise ValueError("publisher DeepFilterNet3 source SHA mismatch/over bound")
    archive=ROOT/"publisher-original.zip"
    archive.write_bytes(body)
    folder=ROOT/"extracted"
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        names=z.namelist()
        if len(names)>100 or any(n.startswith("/") or ".." in Path(n).parts for n in names):
            raise ValueError("unsafe publisher original model zip")
        z.extractall(folder)
    matches=list(folder.rglob("config.ini"))
    if len(matches)!=1:raise ValueError(f"source model config.ini nonunique: {matches}")
    model_path=matches[0].parent
    model_files=[p for p in model_path.rglob("*") if p.is_file()]
    weights=[p for p in model_files if p.suffix in (".best",".ckpt",".pt",".pth",".safetensors")]
    if not weights:raise ValueError("original model has no native checkpoint")
    pack_bytes=sum(p.stat().st_size for p in model_files)
    checks=[{"path":str(p.relative_to(model_path)),"bytes":p.stat().st_size,
             "sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(model_files)]
    model_ready=pack_bytes<MAX_MODEL_BYTES
    # Stable model-pack digest binds every actual original checkpoint and
    # configuration member, not only the compressed upstream archive.
    manifest=hashlib.sha256(b"DEEPFILTERNET3_PACK_V1|")
    for x in checks:
        manifest.update(x["path"].encode("utf-8")+b"\\x00")
        manifest.update(bytes.fromhex(x["sha256"]))
        manifest.update(str(x["bytes"]).encode("ascii")+b"\\n")
    return model_path,archive,body,model_ready,pack_bytes,checks,manifest.hexdigest()


def si_sdr(y,s):
    y=np.asarray(y,dtype=np.float64).reshape(-1)
    s=np.asarray(s,dtype=np.float64).reshape(-1)
    if len(y)!=len(s) or len(s)<30000:raise ValueError("invalid real speech duration")
    y=y-y.mean();s=s-s.mean()
    proj=np.dot(y,s)/(np.dot(s,s)+1e-14)*s
    noise=y-proj
    return float(10*np.log10((np.dot(proj,proj)+1e-12)/(np.dot(noise,noise)+1e-12)))


def run():
    model_path,zip_path,source,under_limit,model_bytes,checks,pack_sha=download_and_extract()
    from df.enhance import init_df,enhance
    import torch

    # Load original publisher native weights & full DSP; a model card or
    # stand-alone ONNX graph that cannot reconstruct speech does not qualify.
    model,df_state,_=init_df(model_base_dir=str(model_path),log_level="ERROR")
    rate=int(df_state.sr())
    if rate!=48000:raise ValueError(f"not the original DFNet3 48kHz DSP: {rate}")
    records=[]
    for name in ("yes_1000ms.wav","no_1000ms.wav"):
        raw=fetch(WAV_BASE+name,400000,WAV_SHA[name])
        with wave.open(io.BytesIO(raw)) as stream:
            if stream.getframerate()!=16000 or stream.getnchannels()!=1 or stream.getsampwidth()!=2:
                raise ValueError("original source WAV mismatch")
            clean16=np.frombuffer(stream.readframes(stream.getnframes()),dtype="<i2").astype(np.float32)/32768.0
        clean=resample_poly(clean16,3,1).astype(np.float32)
        for std in (0.02,0.04,0.08):
            noise=np.random.default_rng(42).standard_normal(len(clean)).astype(np.float32)*std
            noisy=np.clip(clean+noise,-1,1)
            input_tensor=torch.from_numpy(noisy.copy())[None]
            with torch.no_grad():
                out=enhance(model,df_state,input_tensor).detach().cpu().numpy().reshape(-1)
            if not np.all(np.isfinite(out)):raise ValueError("nonfinite original denoise output")
            count=min(len(out),len(clean))
            # Compare only the same source-time samples; no output-dependent
            # target leakage through optimized lag/matched filter fitting.
            lo=4800;hi=count-4800
            if hi-lo<25000:raise ValueError("source clip too short after DSP boundaries")
            before=si_sdr(noisy[lo:hi],clean[lo:hi])
            after=si_sdr(out[lo:hi],clean[lo:hi])
            records.append({
               "original_wav":name,"wav_sha256":WAV_SHA[name],
               "noise_std":std,"baseline_si_sdr_db":round(before,5),
               "enhanced_si_sdr_db":round(after,5),"gain_db":round(after-before,5),
               "denoised_audio_sha256":hashlib.sha256(np.asarray(out,dtype="<f4").tobytes()).hexdigest()
            })
    positives=sum(r["gain_db"]>0 for r in records)
    quality=positives>=5 and min(r["gain_db"] for r in records)>-1
    report={
       "id":"TAI-040","publisher_commit":UPSTREAM_COMMIT,
       "original_publisher_model_zip_sha256":SOURCE_SHA,
       "original_publisher_archive_bytes":len(source),
       "original_native_model_path":str(model_path),
       "actual_native_model_files":checks,
       "original_complete_checkpoint_bytes":model_bytes,
       "original_complete_checkpoint_pack_sha256":pack_sha,
       "complete_checkpoint_under_10mb":bool(under_limit),
       "original_native_cpu_inference":True,
       "original_real_recorded_voice_files":2,
       "seeded_added_noises":3,
       "positive_si_sdr_improvements":positives,
       "quality_gate_pass":bool(quality and under_limit),
       "real_audio_tests":records,
       "promotion_authorized":False,"android_device_tested":False,
       "commercial_rights_approved":False,
       "notes":"Publisher full DeepFilterNet3 native model/DF STFT pipeline; 2 independent real source speech WAVs with Gaussian added noise, fixed same-time comparison. No natural noise or on-device Android, full runtime excluded from model-asset size, no license clearance"
    }
    output=ROOT/"proof.json"
    output.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:report[k] for k in ("id","original_publisher_archive_bytes","original_complete_checkpoint_bytes","original_complete_checkpoint_pack_sha256","actual_native_model_files","complete_checkpoint_under_10mb","positive_si_sdr_improvements","quality_gate_pass","real_audio_tests")},sort_keys=True),flush=True)
    if not report["quality_gate_pass"]:
        print("TAI-040_HOLD: exact original model pack or genuine denoising quality gate failed, no E3",flush=True)


if __name__=="__main__":
    run()

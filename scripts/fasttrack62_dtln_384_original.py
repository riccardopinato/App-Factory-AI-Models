#!/usr/bin/env python3
"""Original DTLN TAI-039 two-stage CPU quality with publisher DSP 384 latency.

Previous 5.4 used the same frame indices in clean and output, despite 512
window / 128 hop (384 samples delay). This experiment applies that *fixed*
architectural delay, never optimizes delay against the scored ground truth.
Failure remains E0 HOLD.
"""
import hashlib
import io
import json
import subprocess
import wave
from pathlib import Path
import numpy as np
from tflite_runtime.interpreter import Interpreter
from scripts.fasttrack53_039_dtln_stream import process,MODELS,SHA
from scripts.fasttrack49_wake_original_frontend import WAV_BASE,WAV_SHA,fetch

ROOT=Path("build/fasttrack62-039")
SOURCE_COMMIT="1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc"
DELAY=512-128


def si_sdr(y,s):
    y=np.asarray(y,dtype=np.float64);s=np.asarray(s,dtype=np.float64)
    y=y-y.mean();s=s-s.mean()
    if float(np.dot(s,s))<1e-10:raise ValueError("silent clean speech reference")
    scale=np.dot(y,s)/(np.dot(s,s)+1e-14)
    projection=scale*s
    noise=y-projection
    return float(10*np.log10((np.dot(projection,projection)+1e-12)/(np.dot(noise,noise)+1e-12)))


def scores(noisy,denoised,clean):
    if len(denoised)!=len(noisy) or len(clean)!=len(noisy):raise ValueError("inconsistent source frame length")
    # Discard 512 clean input samples / matching 384-lag processed samples.
    # This alignment is determined ONLY by original 512/128 architecture,
    # never by maximizing a real-fixture metric.
    start=512;end=len(clean)-512-DELAY
    if end-start<10000:raise ValueError("too little valid independent original audio")
    reference=clean[start:end]
    base=noisy[start:end]
    enhanced=denoised[start+DELAY:end+DELAY]
    if len(enhanced)!=len(reference):raise ValueError("fixed latency alignment invalid")
    return si_sdr(base,reference),si_sdr(enhanced,reference)


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    source=ROOT/"src"
    subprocess.run(["git","clone","--filter=blob:none","https://github.com/breizhn/DTLN.git",str(source)],check=True)
    subprocess.run(["git","-C",str(source),"checkout","--detach",SOURCE_COMMIT],check=True)
    if subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()!=SOURCE_COMMIT:
        raise ValueError("source repository drift")
    # Historical DTLN script uses build/fasttrack53-039/src/ fixed paths.
    base=Path("build/fasttrack53-039")
    base.mkdir(parents=True,exist_ok=True)
    (base/"src").symlink_to(source.resolve(),target_is_directory=True)
    from scripts.fasttrack53_039_dtln_stream import MODELS as original_files
    for p,digest in zip(original_files,SHA):
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise ValueError("original DTLN INT8 model SHA mismatch")
    pack=sum(p.stat().st_size for p in original_files)
    # Model pack digest binds both publisher weight files and their order.\n    payload=[p.read_bytes() for p in original_files]
    package_digest=hashlib.sha256(b"DTLN_2STAGE_PACK_V1\\x00"+payload[0]+payload[1]).hexdigest()
    if pack<=0 or pack>=10_000_000:raise ValueError("complete two-model DTLN exceeds weights limit")
    interpreters=[Interpreter(model_path=str(p),num_threads=1) for p in original_files]
    for x in interpreters:x.allocate_tensors()
    records=[]
    for name in ("yes_1000ms.wav","no_1000ms.wav"):
        raw=fetch(WAV_BASE+name,400000,WAV_SHA[name])
        with wave.open(io.BytesIO(raw)) as stream:
            if stream.getframerate()!=16000 or stream.getnchannels()!=1 or stream.getsampwidth()!=2:
                raise ValueError("unexpected source PCM")
            clean=np.frombuffer(stream.readframes(stream.getnframes()),dtype="<i2").astype(np.float32)/32768.0
        for amplitude in (.02,.04,.08):
            noise=np.random.default_rng(42).standard_normal(len(clean)).astype(np.float32)*amplitude
            mixture=np.clip(clean+noise,-1,1)
            denoised,frames=process(mixture,*interpreters)
            before,after=scores(mixture,denoised,clean)
            records.append({
               "clip":name,"publisher_wav_sha256":WAV_SHA[name],
               "noise_std":amplitude,"fixed_architectural_delay_samples":DELAY,
               "baseline_si_sdr_db":round(before,5),"model_si_sdr_db":round(after,5),
               "gain_db":round(after-before,5),"frames":frames
            })
    positives=sum(row["gain_db"]>0 for row in records)
    strict=(positives>=5 and min(row["gain_db"] for row in records)>-1)
    report={
       "id":"TAI-039","publisher_source_commit":SOURCE_COMMIT,
       "original_two_weight_models":[{"bytes":p.stat().st_size,"sha256":digest} for p,digest in zip(original_files,SHA)],
       "original_total_weight_bytes":pack,
       "original_complete_two_model_pack_sha256":package_digest,
       "native_runtime":"Publisher exact two stage original model, tflite_runtime Linux CPU",
       "real_source_speech_count":2,"original_synthetic_noise_conditions_per_voice":3,
       "frame_length":512,"hop_length":128,"fixed_source_architecture_latency":DELAY,
       "positive_si_sdr_gains":positives,"total_cases":len(records),
       "quality_gate_pass":bool(strict),"cases":records,
       "actual_original_cpu_inference":True,
       "source_and_pack_verified":True,
       "promotion_authorized":False,
       "commercial_rights_approved":False,"android_device_tested":False,
       "limitations":"Two original short speech clips with controlled Gaussian noise, not natural outdoor noise or an independent large corpus; real native DSP and model weights only, no mobile hardware"
    }
    path=ROOT/"quality.json"
    path.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:report[k] for k in ("id","original_total_weight_bytes","original_complete_two_model_pack_sha256","original_two_weight_models","positive_si_sdr_gains","total_cases","quality_gate_pass","cases")},sort_keys=True),flush=True)
    if not strict:print("TAI-039_HOLD quality below fixed E3 gate, no promotion",flush=True)


if __name__=="__main__":
    main()

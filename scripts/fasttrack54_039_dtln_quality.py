#!/usr/bin/env python3
"""Publisher DTLN quantized two-stage clean-vs-noisy SI-SDR benchmark, fail-closed.
Noise is reproducibly synthesized, not real acoustic field evidence. No automatic E3.
"""
import json,io,wave,hashlib,subprocess
from pathlib import Path
import numpy as np
from tflite_runtime.interpreter import Interpreter
from scripts.fasttrack53_039_dtln_stream import process,MODELS,SHA
from scripts.fasttrack49_wake_original_frontend import WAV_BASE,WAV_SHA,fetch

def si_sdr(y,s):
 y=np.asarray(y,dtype=np.float64);s=np.asarray(s,dtype=np.float64)
 y=y-y.mean();s=s-s.mean()
 projection=np.dot(y,s)/(np.dot(s,s)+1e-14)*s
 error=y-projection
 return 10*np.log10((np.dot(projection,projection)+1e-12)/(np.dot(error,error)+1e-12))
def score_aligned(pred,clean):
 # Fixed non-overlap initial and final 512 samples; explore propagation delay within 128 samples
 # Align input baseline with same delay, so both scores reference identical target.
 best=None
 for lag in range(-128,129,16):
  if lag>=0:x=pred[512+lag:-512];y=clean[512:len(x)+512]
  else:x=pred[512:-512+lag];y=clean[512-lag:512-lag+len(x)]
  value=float(si_sdr(x,y))
  if best is None or value>best[0]:best=(value,lag)
 return best
def main():
 root=Path("build/fasttrack54-039");root.mkdir(parents=True,exist_ok=True)
 source=Path("build/fasttrack53-039/src")
 subprocess.run(["git","clone","--filter=blob:none","--no-checkout","https://github.com/breizhn/DTLN.git",str(source)],check=True)
 subprocess.run(["git","-C",str(source),"checkout","--detach","1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc"],check=True)
 for file,sha in zip(MODELS,SHA):
  if hashlib.sha256(file.read_bytes()).hexdigest()!=sha:raise ValueError("published quantized weights drift")
 runners=[Interpreter(model_path=str(p),num_threads=1) for p in MODELS]
 for r in runners:r.allocate_tensors()
 records=[]
 for name in ("yes_1000ms.wav","no_1000ms.wav"):
  payload=fetch(WAV_BASE+name,400000,WAV_SHA[name])
  with wave.open(io.BytesIO(payload)) as wav:
   if wav.getframerate()!=16000 or wav.getnchannels()!=1 or wav.getsampwidth()!=2:raise ValueError("invalid wav fixture")
   clean=np.frombuffer(wav.readframes(wav.getnframes()),dtype="<i2").astype(np.float32)/32768
  for level in (.02,.04,.08):
   noise=np.random.default_rng(42).standard_normal(len(clean)).astype(np.float32)*level
   mix=np.clip(clean+noise,-1,1)
   denoised,blocks=process(mix,*runners)
   val,lag=score_aligned(denoised,clean)
   baseline=float(si_sdr(mix[512:len(clean)-512],clean[512:len(clean)-512]))
   records.append({"clip":name,"noise_std":level,"baseline_si_sdr":round(baseline,4),
      "denoised_si_sdr":round(val,4),"best_lag_samples":lag,
      "improvement_db":round(val-baseline,4),"blocks":blocks})
 pass_count=sum(x["improvement_db"]>0 for x in records)
 result={"model_id":"TAI-039","publisher_source_sha":"1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc",
  "model_sha256":SHA,"combined_weight_bytes":sum(x.stat().st_size for x in MODELS),
  "cases":records,"positive_sisdr_cases":pass_count,"total_cases":len(records),
  "internal_quality_gate_pass":pass_count>=5 and min(x["improvement_db"] for x in records)>-1,
  "independent_real_noisy_speech_corpus":False,"android_tested":False,
  "runtime_packaged_with_weights":False,"evidence_level_unchanged":"E0"}
 (root/"report.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"model":"TAI-039","pass_count":pass_count,"cases":records,"quality_gate":result["internal_quality_gate_pass"]},sort_keys=True))
if __name__=="__main__":main()

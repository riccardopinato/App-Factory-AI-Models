#!/usr/bin/env python3
"""Four distinct upstream EXPERIMENTAL microWakeWord original models; no grade changes.

Official pinned ESPHome checkpoint, manifest and original C audio frontend.
Original publisher labels experiment models minimally trained / unsupported.
Lab positive clips are explicitly synthesized here using espeak-ng (NOT human).
"""
import argparse,hashlib,io,json,math,subprocess,tempfile,wave
from pathlib import Path
import numpy as np
from scripts.fasttrack49_wake_original_frontend import (
    SOURCE_COMMIT,WAV_BASE,WAV_SHA,fetch,pcm_from_wav,original_c_features,infer
)
STEMS={
    "hey_home_assistant":"Hey Home Assistant",
    "okay_computer":"Okay Computer",
    "choo_choo_homie":"Choo Choo Homie",
    "hey_peppa_pig":"Hey Peppa Pig",
}
SOURCE_ROOT=f"https://raw.githubusercontent.com/esphome/micro-wake-word-models/{SOURCE_COMMIT}/models/v2/experiments"
KNOWN_EXISTING_MODELS={
 "0689abe1912a95a3318a0d8cb2e67bad0cbcfe3e24dd6e050c75debddfb6f891",
 "21a7976add39ee24ec96c63d96b7aaa18e24d1d9824b963e451da8feb4b78b77",
 "c2a9b6ed51182db72e014781d5a4ece1929dc232a40b5b4be384f0295f0e1571",
}
def get(url,cap):
 import urllib.request
 if not url.startswith(SOURCE_ROOT+"/"):
  raise ValueError("not original immutable source")
 with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"TinyAI-OriginalWake67/1"}),timeout=55) as resp:
  raw=resp.read(cap+1)
 if not raw or len(raw)>cap:raise ValueError("original model size cap failed")
 return raw

def speak(phrase,speed,voice):
 with tempfile.TemporaryDirectory() as temp:
  path=Path(temp)/"utterance.wav"
  subprocess.run(["espeak-ng","-v",voice,"-s",str(speed),"-a","150",
                  "-w",str(path),phrase],check=True,capture_output=True,timeout=25)
  raw=path.read_bytes()
 with wave.open(io.BytesIO(raw),"rb") as wav:
  rate=wav.getframerate()
  if wav.getnchannels()!=1 or wav.getsampwidth()!=2 or rate not in (16000,22050,24000,48000):
   raise ValueError(f"unapproved espeak PCM rate/format: {rate}")
  pcm=np.frombuffer(wav.readframes(wav.getnframes()),dtype="<i2").copy()
 if rate!=16000:
  from scipy.signal import resample_poly
  g=math.gcd(rate,16000)
  pcm=np.clip(np.rint(resample_poly(pcm.astype(np.float64),16000//g,rate//g)),-32768,32767).astype("<i2")
 pcm=np.concatenate([np.zeros(1600,dtype=np.int16),pcm,np.zeros(6400,dtype=np.int16)])
 return pcm,hashlib.sha256(raw).hexdigest()

def run(stem):
 name=STEMS[stem]
 model=get(SOURCE_ROOT+"/"+stem+".tflite",9_999_999)
 manifest=get(SOURCE_ROOT+"/"+stem+".json",4096)
 params=json.loads(manifest)
 if params.get("type")!="micro" or params.get("wake_word")!=name:
  raise ValueError("original publisher wake-word model mismatch")
 cfg=params["micro"]
 if params.get("model")!=stem+".tflite":
  raise ValueError("original manifest model filename mismatch")
 model_sha=hashlib.sha256(model).hexdigest()
 if model_sha in KNOWN_EXISTING_MODELS:raise ValueError("duplicate existing certified source model")
 threshold=float(cfg["probability_cutoff"]);window=int(cfg["sliding_window_size"])
 if not .75<=threshold<=1 or not 1<=window<=15:raise ValueError("publisher config invalid")
 positives=[]
 for speed,voice in ((130,"en-us"),(165,"en-gb"),(195,"en-us")):
  pcm,source_sha=speak(name,speed,voice)
  observation=infer(model,original_c_features(pcm),threshold,window)
  positives.append({"phrase":name,"speed":speed,"voice":voice,"source":"espeak-ng generated synthetic TTS",
                    "source_sha256":source_sha,**observation})
 negatives=[]
 for filename in WAV_SHA:
  audio=fetch(WAV_BASE+filename,400000,WAV_SHA[filename])
  obs=infer(model,original_c_features(pcm_from_wav(audio)),threshold,window)
  negatives.append({"phrase":filename,"source":"original TFLM recorded/silence WAV",
                    "source_sha256":WAV_SHA[filename],**obs})
 for distractor in ("Okay Nabu","Hey Jarvis"):
  pcm,source_sha=speak(distractor,160,"en-us")
  obs=infer(model,original_c_features(pcm),threshold,window)
  negatives.append({"phrase":distractor,"source":"espeak-ng competing wake word",
                    "source_sha256":source_sha,**obs})
 hits=sum(bool(x["triggered"]) for x in positives)
 false_hits=sum(bool(x["triggered"]) for x in negatives)
 gate=(hits>=2 and false_hits==0 and len(model)+len(manifest)<10_000_000)
 pack=hashlib.sha256(b"MICROWAKE_EXPERIMENT_V1|"+model+manifest).hexdigest()
 output={
  "id":"TAI-006","exact_variant":stem,"official_source_commit":SOURCE_COMMIT,
  "original_experiments_tflite_path":f"models/v2/experiments/{stem}.tflite",
  "original_experiments_json_path":f"models/v2/experiments/{stem}.json",
  "publisher_warning":"Upstream marks experimental models minimally trained, tested and unsupported",
  "model_bytes":len(model),"model_sha256":model_sha,
  "manifest_bytes":len(manifest),"manifest_sha256":hashlib.sha256(manifest).hexdigest(),
  "complete_original_pack_bytes":len(model)+len(manifest),"complete_pack_sha256":pack,
  "original_publisher_cutoff":threshold,"original_publisher_window":window,
  "original_microfrontend":"pymicro-features 2.0.2 C implementation at 16kHz, 40 bands, original stateful TFLite inference",
  "positive_trials":positives,"negative_trials":negatives,
  "synthetic_positive_hits":hits,"synthetic_positive_total":len(positives),
  "negative_false_activations":false_hits,"negative_total":len(negatives),
  "narrow_lab_gate_pass":bool(gate),"actual_CPU_inference":True,
  "evidence_level_unchanged":"E0","android_device_tested":False,
  "commercial_rights_approved":False,
  "limits":"Experimental publisher explicitly unsupported; espeak-ng synthetic positive test voices only, not real positive wake word speakers; original mini WAV negatives, not hours of environmental noise; no E4/E5"
 }
 path=Path("build/fasttrack67")/(stem+".json");path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
 print(json.dumps({k:output[k] for k in ("exact_variant","model_bytes","model_sha256","manifest_sha256","complete_original_pack_bytes","complete_pack_sha256","synthetic_positive_hits","negative_false_activations","narrow_lab_gate_pass","positive_trials","negative_trials")},sort_keys=True),flush=True)
 if not gate:print(f"TAI-006_{stem}_HOLD: original experimental model did not meet fixed narrow lab gate",flush=True)
if __name__=="__main__":
 parser=argparse.ArgumentParser()
 parser.add_argument("--variant",choices=STEMS,required=True)
 run(parser.parse_args().variant)

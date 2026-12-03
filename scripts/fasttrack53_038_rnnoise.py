#!/usr/bin/env python3
"""TAI-038 original Xiph RNNoise source+model gates, no untested release claims."""
import hashlib,json,subprocess,urllib.request
from pathlib import Path
from scripts.rnnoise_source_discovery import SOURCE_COMMIT,MODEL_ARCHIVE_SHA,MODEL_URL
def main():
 root=Path("build/fasttrack53-038");root.mkdir(parents=True,exist_ok=True)
 subprocess.run(["git","clone","--filter=blob:none","--no-checkout","https://github.com/xiph/rnnoise.git",str(root/"src")],check=True)
 subprocess.run(["git","-C",str(root/"src"),"checkout","--detach",SOURCE_COMMIT],check=True)
 revision=subprocess.check_output(["git","-C",str(root/"src"),"rev-parse","HEAD"],text=True).strip()
 if revision!=SOURCE_COMMIT:raise ValueError("source revision mismatch")
 with urllib.request.urlopen(urllib.request.Request(MODEL_URL,headers={"User-Agent":"FastTrack53/1.0"}),timeout=90) as r:
  first=r.read(10000001)
 measured=len(first)
 below=measured<=10000000
 result={"model_id":"TAI-038","source_commit":revision,"original_model_archive_url":MODEL_URL,
 "archive_expected_sha256":MODEL_ARCHIVE_SHA,"transport_bytes_at_least":measured,
 "source_clone_verified":True,"model_archive_under_10mb":below,
 "exact_model_sha_verified":False,"inference_tested":False,"evidence_level_unchanged":"E0",
 "blocker":"official RNNoise model archive exceeds 10MB capped scan or needs detached compact weight extraction; cannot certify complete under-10MB pack",
 "device_tested":False}
 if below:
  digest=hashlib.sha256(first).hexdigest()
  if digest!=MODEL_ARCHIVE_SHA:raise ValueError("publisher archive changed")
  result["exact_model_sha_verified"]=True
  result["blocker"]="model archive authenticated, but extracted executable weights and real denoising with SNR benchmark not yet tested"
 path=root/"report.json";path.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
 print(json.dumps(result,sort_keys=True))
if __name__=="__main__":main()

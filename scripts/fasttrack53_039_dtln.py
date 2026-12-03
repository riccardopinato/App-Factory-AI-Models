#!/usr/bin/env python3
"""TAI-039: inspect immutable publisher repository, exact quantized TFLite and execution if present."""
import hashlib,json,subprocess
from pathlib import Path
COMMIT="1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc"
def main():
 root=Path("build/fasttrack53-039");root.mkdir(parents=True,exist_ok=True)
 src=root/"src"
 subprocess.run(["git","clone","--filter=blob:none","--no-checkout","https://github.com/breizhn/DTLN.git",str(src)],check=True)
 subprocess.run(["git","-C",str(src),"checkout","--detach",COMMIT],check=True)
 sha=subprocess.check_output(["git","-C",str(src),"rev-parse","HEAD"],text=True).strip()
 if sha!=COMMIT:raise ValueError("DTLN source commit mismatch")
 tracked=subprocess.check_output(["git","-C",str(src),"ls-files"],text=True).splitlines()
 tflites=[name for name in tracked if name.lower().endswith(".tflite")]
 q=[name for name in tflites if any(k in name.lower() for k in ("int8","quant","integer"))]
 models=[]
 for filename in q:
  file=src/filename
  if not file.exists():continue
  data=file.read_bytes()
  models.append({"path":filename,"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()})
 result={"model_id":"TAI-039","publisher_source_commit":sha,"original_tflite_paths":tflites,
 "named_quantized_tflite_paths":q,"tracked_quantized_checkpoints":models,
 "complete_two_stage_int8_pack_verified":False,"original_audio_inference_tested":False,
 "evidence_level_unchanged":"E0",
 "blocker":"quantized DTLN is a proposal, not a fully confirmed publisher two-stage runnable checkpoint with test corpus",
 "android_tested":False}
 (root/"report.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
 print(json.dumps(result,sort_keys=True))
if __name__=="__main__":main()

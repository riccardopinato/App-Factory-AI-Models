#!/usr/bin/env python3
"""Source-pinned official DeepFilterNet model inventory, select actual lite checkpoint only."""
import hashlib,json,subprocess
from pathlib import Path
COMMIT="7b14b895fe7fc42cab72b4a4c1e49c982bd6404b"
def main():
 root=Path("build/fasttrack54-040");root.mkdir(parents=True,exist_ok=True)
 src=root/"src"
 subprocess.run(["git","clone","--filter=blob:none","--no-checkout","https://github.com/Rikorose/DeepFilterNet.git",str(src)],check=True)
 subprocess.run(["git","-C",str(src),"checkout","--detach",COMMIT],check=True)
 files=subprocess.check_output(["git","-C",str(src),"ls-files"],text=True).splitlines()
 checkpoints=[x for x in files if x.lower().endswith((".onnx",".pt",".pth",".tflite",".safetensors",".h5"))]
 found=[]
 for x in checkpoints:
  p=src/x
  if p.is_file():found.append({"path":x,"bytes":p.stat().st_size,
    "sha256":hashlib.sha256(p.read_bytes()).hexdigest() if p.stat().st_size<10000000 else None})
 report={"model_id":"TAI-040","publisher_commit":COMMIT,"tracked_model_files":found,
 "candidate_model_names":checkpoints,
 "lite_checkpoint_complete_pack_verified":False,
 "offline_denoising_tested":False,"runtime_dependencies_packaged":False,
 "evidence_level_unchanged":"E0",
 "note":"DeepFilterNet source models are not automatically a <10MB complete runtime+DSP pack."}
 (root/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"model":"TAI-040","tracked_checkpoints":len(checkpoints),"verified_small_assets":len(found),"promotion":False},sort_keys=True))
if __name__=="__main__":main()

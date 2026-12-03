#!/usr/bin/env python3
"""Source-pinned Piper original repo inventory; x_low means architecture not <=10MB guarantee."""
import hashlib,json,subprocess
from pathlib import Path
COMMIT="73c04d81d5590ecc46e522de3601ce7fb29fc2be"
def main():
 root=Path("build/fasttrack54-042");root.mkdir(parents=True,exist_ok=True)
 src=root/"src"
 subprocess.run(["git","clone","--filter=blob:none","--no-checkout","https://github.com/rhasspy/piper.git",str(src)],check=True)
 subprocess.run(["git","-C",str(src),"checkout","--detach",COMMIT],check=True)
 files=subprocess.check_output(["git","-C",str(src),"ls-files"],text=True).splitlines()
 voices=[x for x in files if x.endswith((".onnx",".onnx.json")) and ("x_low" in x or "x-low" in x)]
 report={"model_id":"TAI-042","publisher_source_commit":COMMIT,
 "tracked_x_low_voice_assets":voices,"complete_voice_checkpoint_verified":False,
 "phonemizer_and_language_data_under_10mb_verified":False,
 "source_builtin_x_low_voices":len(voices),"inference_tested":False,
 "evidence_level_unchanged":"E0",
 "blocker":"Piper source repo is not an immutable <=10MB complete voice checkpoint+config+phonemizer pack."}
 (root/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"model":"TAI-042","tracked_x_low_assets":len(voices),"promotion":False},sort_keys=True))
if __name__=="__main__":main()

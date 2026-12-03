#!/usr/bin/env python3
"""Verify ORIGINAL eSpeak NG CMake binary voice production from pinned Git commit.

This engine is not a neural checkpoint. Packaging all runtime resources and
commercial redistribution still require independent review; remain E0.
"""
import argparse,hashlib,json,math,struct,wave
from pathlib import Path
COMMIT="ee9fa7cc4704d683020526f47a9655f14c8d5f4c"

def run(build_root:Path):
 samples=[]
 for lang in ("it","en"):
  path=build_root/f"tts-{lang}.wav"
  with wave.open(str(path),"rb") as wav:
   n=wav.getnframes();rate=wav.getframerate();channels=wav.getnchannels()
   width=wav.getsampwidth();raw=wav.readframes(n)
  if rate not in (16000,22050,24000,44100) or channels!=1 or width!=2 or n<rate//4:
   raise ValueError(f"{lang}: invalid actual voice WAV")
  pcm=struct.unpack("<"+str(n)+"h",raw)
  rms=math.sqrt(sum(v*v for v in pcm)/max(n,1))
  if rms<10:raise ValueError(f"{lang}: near silent TTS")
  samples.append({"language":lang,"wav_bytes":path.stat().st_size,"wav_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"frames":n,"sample_rate":rate,"rms_pcm16":round(rms,3)})
 root=build_root/"upstream"/"build"
 data=root/"espeak-ng-data"
 if not data.exists():raise ValueError("built original voice resources missing")
 members=[p for p in data.rglob("*") if p.is_file()]
 if not members:raise ValueError("empty original built runtime data")
 library=sorted(p for p in root.rglob("*") if p.is_file() and (p.name.startswith("libespeak") or p.name=="espeak-ng"))
 size_data=sum(p.stat().st_size for p in members)
 result={"model_id":"TAI-041","original_upstream_commit":COMMIT,
         "source_repo":"espeak-ng/espeak-ng","engine_type":"non_neural_offline_TTS",
         "speech_samples":samples,"original_data_files":len(members),"all_language_data_bytes":size_data,
         "original_binary_library_candidates":[{"relative_path":str(p.relative_to(root)),"bytes":p.stat().st_size} for p in library[:12]],
         "all_language_data_below_10MB":size_data<10000000,
         "minimal_English_Italian_pack_verified":False,
         "android_tested":False,"redistribution_rights_approved":False,
         "evidence_level_unchanged":"E0",
         "scope":"original source-built engine speaks two language tests, not phonetic quality, native Android or portable full pack"}
 out=build_root/"report.json"
 out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"model":"TAI-041","samples":samples,"all_data_bytes":size_data,"promotion":False},sort_keys=True),flush=True)

if __name__=="__main__":
 parser=argparse.ArgumentParser()
 parser.add_argument("--root",type=Path,default=Path("build/fasttrack51-espeak"))
 args=parser.parse_args()
 run(args.root)

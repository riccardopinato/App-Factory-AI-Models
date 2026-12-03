#!/usr/bin/env python3
"""Source-built original eSpeak NG: test compact bilingual assets against full pack.

E3 *candidate evidence only*: exact original source SHA, two real Italian and
English speech phrases, bit-exact subset-to-full WAVs, actual size measurements.
No device/legal E4/E5 and no new registry grade until full review.
"""
import argparse,hashlib,json,math,os,shutil,struct,subprocess,wave
from pathlib import Path
COMMIT="ee9fa7cc4704d683020526f47a9655f14c8d5f4c"
FIXTURES={
 "it":["Buongiorno, questa è una prova della voce italiana.",
       "Oggi ho segnato un appuntamento sul calendario."],
 "en":["Good morning, this is a source-built offline voice.",
       "Please save these notes for tomorrow morning."]
}
CORE={"phondata","phonindex","phontab","intonations"}

def generate(binary,asset_parent,language,text,target):
 env=os.environ.copy()
 env["ESPEAK_DATA_PATH"]=str(asset_parent.resolve())
 p=subprocess.run([str(binary.resolve()),"-v",language,"-w",str(target.resolve()),text],
                  env=env,capture_output=True,text=True,timeout=30)
 if p.returncode!=0 or not target.exists():
  raise ValueError(f"{language}: actual binary failed with selected assets: {p.stderr[-1200:]}")
 with wave.open(str(target),"rb") as wav:
  n=wav.getnframes();rate=wav.getframerate();channels=wav.getnchannels()
  width=wav.getsampwidth();raw=wav.readframes(n)
 if channels!=1 or width!=2 or n<rate//4:raise ValueError(f"{language}: corrupt/minimal-silence WAV")
 vals=struct.unpack("<"+str(n)+"h",raw)
 rms=math.sqrt(sum(v*v for v in vals)/max(1,n))
 if rms<10:raise ValueError(f"{language}: near-silent synthesized output")
 return {"wav_sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
         "frames":n,"sample_rate":rate,"rms_pcm16":round(rms,3)}

def run(root):
 build=root/"upstream"/"build"
 data=build/"espeak-ng-data"
 binary=build/"src"/"espeak-ng"
 if not data.exists() or not binary.exists():raise ValueError("unbuilt original upstream source")
 checkout=subprocess.check_output(["git","-C",str(root/"upstream"),"rev-parse","HEAD"],text=True).strip()
 if checkout!=COMMIT:raise ValueError("source is not exact pinned upstream")
 pack=root/"minipack";dest=pack/"espeak-ng-data"
 if dest.exists():raise ValueError("refusing to overwrite previous package")
 dest.mkdir(parents=True)
 all_selected=[]
 for file in sorted(data.iterdir()):
  if file.is_file() and (file.name in CORE or file.name.startswith(("en_","it_"))):
   shutil.copy2(file,dest/file.name);all_selected.append(file.name)
 if not CORE<=set(all_selected):raise ValueError("missing core voice signal tables")
 if not {"en_dict","it_dict"}<=set(all_selected):raise ValueError("Italian/English compiled dictionary missing")
 if not (data/"voices").is_dir():raise ValueError("original voice definitions missing")
 shutil.copytree(data/"voices",dest/"voices")
 # Modern eSpeak NG stores language descriptors separately under lang/<family>.
 # The 'voices' tree alone holds voice variants, NOT all language identifiers.
 if (data/"lang").is_dir():
  shutil.copytree(data/"lang",dest/"lang")
 else:
  raise ValueError("original language definition directory missing; cannot claim bilingual pack")
 cases=[]
 for language,phrases in FIXTURES.items():
  for index,phrase in enumerate(phrases):
   full=root/f"full-{language}-{index}.wav"
   mini=root/f"mini-{language}-{index}.wav"
   a=generate(binary,build,language,phrase,full)
   b=generate(binary,pack,language,phrase,mini)
   if a["wav_sha256"]!=b["wav_sha256"]:
    raise ValueError(f"{language}: compact original pack disagrees with full pack")
   cases.append({"language":language,"fixture":index,
     "full_wav_sha256":a["wav_sha256"],"compact_wav_sha256":b["wav_sha256"],
     "waveforms_identical":True,"sample_rate":b["sample_rate"],"frames":b["frames"],"rms":b["rms_pcm16"]})
 files=sorted(p for p in dest.rglob("*") if p.is_file())
 total=sum(p.stat().st_size for p in files)
 digest=hashlib.sha256()
 for p in files:
  relative=p.relative_to(dest).as_posix().encode()
  payload=p.read_bytes()
  digest.update(len(relative).to_bytes(4,"big")+relative+
                len(payload).to_bytes(8,"big")+hashlib.sha256(payload).digest())
 executable=binary.stat().st_size
 libraries=[p for p in build.rglob("*") if p.is_file() and p.name.startswith("libespeak") and ".so" in p.name]
 largest=max((p.stat().st_size for p in libraries),default=0)
 combined=total+executable+largest
 result={"model_id":"TAI-041","original_upstream_commit":COMMIT,
         "source_engine":"eSpeak NG C original, non-neural",
         "positive_inference_cases":cases,"compact_voice_data_files":len(files),
         "compact_voice_data_bytes":total,"compact_manifest_sha256":digest.hexdigest(),
         "original_executable_bytes":executable,"native_library_max_bytes":largest,
         "data_binary_library_combined_upper_estimate":combined,
         "combined_under_10mb":combined<10000000,
         "exact_full_pack_footprint_unknown_other_deps":True,
         "evidence_level_unchanged":"E0","android_device_tested":False,
         "commercial_redistribution_approved":False,
         "limitations":"2 phrases/language, exact-waveform functional check only, no pronunciation MOS or Android; system linked dependencies not fully included"}
 (root/"mini-report.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"model":"TAI-041","cases":len(cases),"compact_bytes":total,"combined_approx":combined,"under_10mb":combined<10000000,"promotion":False},sort_keys=True),flush=True)

if __name__=="__main__":
 parser=argparse.ArgumentParser()
 parser.add_argument("--root",type=Path,default=Path("build/fasttrack51-espeak"))
 args=parser.parse_args();run(args.root)

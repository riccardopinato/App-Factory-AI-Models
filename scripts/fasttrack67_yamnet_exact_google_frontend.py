#!/usr/bin/env python3
"""TAI-007: actual original Google YAMNet signal frontend + distinct community INT8 TFLM model.

Compares source-recorded original Google Cat to original TensorFlow Lite Micro
recorded YES/NO and synthetic silence. Uses exact TF Authors original pinned
features.py/params.py, not the previously-failed SciPy approximate mel bins.
No grade promotion without strict measured semantic discrimination and original
model/label map source integrity.
"""
import csv,hashlib,io,json,sys,tempfile,urllib.request
from pathlib import Path
import numpy as np
from tflite_runtime.interpreter import Interpreter
from huggingface_hub import HfApi,hf_hub_download
from scripts.fasttrack61_yamnet_int8_original import REPO,exact_original_audio
from scripts.fasttrack49_wake_original_frontend import WAV_BASE,WAV_SHA,pcm_from_wav,fetch as verified_wav
import tensorflow as tf

GOOGLE_COMMIT="bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd"
ORIGINAL={
 "features.py":"9b1cf7775db8cd29b154a6703da033566284bced",
 "params.py":"306c94218d942e1232d50e05a975f1cba7ca6ad3",
}
GOOGLE_ROOT=f"https://raw.githubusercontent.com/tensorflow/models/{GOOGLE_COMMIT}/research/audioset/yamnet/"
def original_python(root):
 for name,expected in ORIGINAL.items():
  url=GOOGLE_ROOT+name
  with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"TinyAI-Google-YAMNet-Exact-Frontend/1"}),timeout=60) as res:
   data=res.read(100_001)
  gitsha=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\x00"+data).hexdigest()
  if not data or len(data)>100_000 or gitsha!=expected:
   raise ValueError(f"Original Google YAMNet {name} immutable Git blob mismatch")
  (root/name).write_bytes(data)
 sys.path.insert(0,str(root))
 import features,params
 return features,params

def original_mel(wav,features,params):
 p=params.Params(sample_rate=16000,patch_hop_seconds=0.48)
 wave=tf.convert_to_tensor(np.asarray(wav,dtype=np.float32),dtype=tf.float32)
 wave=features.pad_waveform(wave,p)
 _,patches=features.waveform_to_log_mel_spectrogram_patches(wave,p)
 result=patches[0].numpy()
 if result.shape!=(96,64) or not np.isfinite(result).all():
  raise ValueError(f"Original source Google frontend produced unexpected shape {result.shape}")
 return result

def infer(it,patch,cat_index,labels):
 inp=it.get_input_details()[0];out=it.get_output_details()[0]
 ishape=tuple(int(x) for x in inp["shape"])
 if inp["dtype"] not in (np.int8,np.uint8) or out["dtype"] not in (np.int8,np.uint8):
  raise ValueError("distinct model is NOT genuine full INT8 input/output")
 scale,zero=inp["quantization"]
 if scale<=0:raise ValueError("invalid input INT8 quantization")
 x=np.clip(np.rint(patch/scale+zero),-128 if inp["dtype"]==np.int8 else 0,
            127 if inp["dtype"]==np.int8 else 255).astype(inp["dtype"])
 if ishape==(1,96,64):x=x[None,:,:]
 elif ishape==(1,96,64,1):x=x[None,:,:,None]
 elif ishape==(1,1,96,64):x=x[None,None,:,:]
 else:raise ValueError(f"Original model input shape unsupported {ishape}")
 it.set_tensor(inp["index"],x);it.invoke()
 value=it.get_tensor(out["index"]).reshape(-1).astype(np.float32)
 if len(value)!=521:raise ValueError("not YAMNet 521 class output")
 outscale,outzero=out["quantization"]
 if outscale<=0:raise ValueError("no original quantized score scale")
 scores=(value-outzero)*outscale
 ranking=np.argsort(scores)[::-1]
 return {"cat_score":round(float(scores[cat_index]),6),"cat_rank":int(np.where(ranking==cat_index)[0][0])+1,
         "top5":[{"label":labels[int(i)],"score":round(float(scores[i]),6)} for i in ranking[:5]]}

def main():
 api=HfApi();revision=api.model_info(REPO).sha
 if not revision or len(revision)!=40:raise ValueError("not a frozen HF source revision")
 model=Path(hf_hub_download(REPO,"yamnet.tflite",revision=revision)).read_bytes()
 classes=Path(hf_hub_download(REPO,"yamnet_class_map.csv",revision=revision)).read_bytes()
 with io.StringIO(classes.decode("utf-8-sig")) as stream:
  rows=list(csv.DictReader(stream))
 if len(rows)!=521:raise ValueError("invalid original YAMNet 521-class labels")
 labels=[str(row.get("display_name",row.get("label",""))) for row in rows]
 cat=next((i for i,x in enumerate(labels) if x.strip().casefold()=="cat"),None)
 if cat is None:raise ValueError("YAMNet Cat label missing")
 pack=len(model)+len(classes)
 if pack>=10_000_000:raise ValueError("model+class_map exceeds 10MB")
 it=Interpreter(model_content=model,num_threads=2);it.allocate_tensors()
 records=[]
 with tempfile.TemporaryDirectory() as td:
  features,params=original_python(Path(td))
  cat_wave,cat_source_bytes=exact_original_audio()
  inputs=[("cat_original_google_recorded",cat_wave),
          ("silence",np.zeros_like(cat_wave))]
  for name in ("yes_1000ms.wav","no_1000ms.wav"):
   raw=verified_wav(WAV_BASE+name,400000,WAV_SHA[name])
   inputs.append((name,pcm_from_wav(raw).astype(np.float32)/32768.0))
  for label,wave in inputs:
   patch=original_mel(wave,features,params)
   records.append({"label":label,"source":"original Google Cat or TensorFlow TFLM recorded speech/silence",
      "original_mel_sha256":hashlib.sha256(np.asarray(patch,dtype="<f4").tobytes()).hexdigest(),
      **infer(it,patch,cat,labels)})
 observed=records[0];negatives=records[1:]
 gap=round(observed["cat_score"]-max(x["cat_score"] for x in negatives),6)
 gate=observed["cat_score"]>=.20 and observed["cat_rank"]<=5 and gap>=.10
 report={"id":"TAI-007","model_repo":REPO,"hf_revision":revision,
   "model_bytes":len(model),"model_sha256":hashlib.sha256(model).hexdigest(),
   "class_map_bytes":len(classes),"class_map_sha256":hashlib.sha256(classes).hexdigest(),
   "complete_pack_bytes":pack,"original_google_features_commit":GOOGLE_COMMIT,
   "original_google_features_git_blobs":ORIGINAL,
   "real_source_cat_pcm_original_sha256":"f2a00c3a3e7596f1541c4cbd59d6034a674b76ae9c53c8784882345c044da558",
   "original_google_cat_source_bytes":cat_source_bytes,
   "original_frontend_exact_TF_code":True,"recorded_negatives":2,
   "native_INT8_TFLite_CPU_inference":True,"quality_cases":records,
   "cat_margin_over_strongest_control":gap,"quality_gate_pass":bool(gate),
   "evidence_level_unchanged":"E0","android_device_tested":False,
   "commercial_rights_approved":False,
   "limits":"1 original cat sound, 2 original English recorded words and silence only. Original Google YAMNet frontend exact, third-party quantization may have synthetic calibration, independent large labeled AudioSet evaluation/Android still missing."}
 out=Path("build/fasttrack67-yamnet/exact_google_mel.json")
 out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps({k:report[k] for k in (
  "id","hf_revision","complete_pack_bytes","model_sha256","class_map_sha256","cat_margin_over_strongest_control","quality_gate_pass","quality_cases")},sort_keys=True),flush=True)
 if not gate:print("TAI-007_HOLD: exact Google YAMNet frontend still fails fixed independent real audio class quality gate",flush=True)
if __name__=="__main__":main()

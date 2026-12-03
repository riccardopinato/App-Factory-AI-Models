#!/usr/bin/env python3
"""Real original Google mini Speech Commands go/stop INT8 classifier on speaker-disjoint WAVs.

Not generic wakeword; no spoofing of microWakeWord TAI-029-032. E3 technical
candidate ONLY if real original source and held-out speaker quality pass.
"""
import hashlib,io,json,urllib.request,zipfile,os
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score,precision_score,recall_score,confusion_matrix,accuracy_score
from scipy.io import wavfile
URL="https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"\nSOURCE_SHA256="49650f2341b26d886b46b3f4fb8fed59e30300b17550f1ee4a768b3106cf93a0"

def fft_features(signal):
 from scipy.signal import stft
 if len(signal)<16000:signal=np.pad(signal,(0,16000-len(signal)))
 if len(signal)>16000:signal=signal[:16000]
 _,_,power=stft(signal.astype(np.float32)/32768.0,fs=16000,nperseg=400,noverlap=240)
 # preserve time (4 bins x 40 frequency bands), order matters: GO vs STOP
 z=np.log1p(np.abs(power[:160,:]) * 300)
 # 10 temporal bins, 40 frequency bins; 400 float inputs per 1-second clip
 z=z.reshape(40,4,z.shape[1]).mean(axis=1)
 bins=np.array_split(np.arange(z.shape[1]),10)
 return np.concatenate([z[:,ix].mean(axis=1) for ix in bins]).astype(np.float32)

def main():
 import tensorflow as tf
 tf.keras.utils.set_random_seed(42);tf.config.threading.set_intra_op_parallelism_threads(2)
 with urllib.request.urlopen(urllib.request.Request(URL,headers={"User-Agent":"AppFactory-FastTrack56/1.0"}),timeout=120) as r:
  data=r.read(420_000_001)
 if not data or len(data)>420_000_000:raise ValueError("Google original mini speech commands zip exceeds download cap")
 source_sha=hashlib.sha256(data).hexdigest()
 if source_sha!=SOURCE_SHA256:raise ValueError("Google original mini Speech Commands source checksum drift")
 features=[];labels=[];groups=[];filehashes=[]
 with zipfile.ZipFile(io.BytesIO(data)) as archive:
  names=archive.namelist()
  if any(n.startswith("/") or ".." in Path(n).parts for n in names):raise ValueError("unsafe Google speech archive")
  items=[(name,label) for name in sorted(names) for label,word in ((0,"stop"),(1,"go"))
          if f"/{word}/" in f"/{name}" and name.lower().endswith(".wav") and not Path(name).name.startswith("._") and "__MACOSX" not in name]
  for name,label in items:
   raw=archive.read(name)
   sr,w=wavfile.read(io.BytesIO(raw))
   if sr!=16000 or w.dtype!=np.int16 or w.ndim!=1:raise ValueError("unknown source audio format")
   features.append(fft_features(w));labels.append(label)
   speaker=Path(name).stem.split("_nohash_")[0]
   groups.append(speaker)
   filehashes.append(hashlib.sha256(raw).hexdigest())
 x=np.stack(features);y=np.array(labels,dtype=np.int32);groups=np.array(groups)
 if min(np.bincount(y))<500 or len(set(groups))<50:raise ValueError("insufficient real original speech speakers")
 train,test=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(x,y,groups))
 if set(groups[train])&set(groups[test]):raise ValueError("speaker leakage across train/test")
 # training-only mean and std; fixed 400-bin FFT front end verified
 mean=x[train].mean(axis=0);std=x[train].std(axis=0)+1e-5
 xtr=np.clip((x[train]-mean)/std,-6,6);xte=np.clip((x[test]-mean)/std,-6,6)
 model=tf.keras.Sequential([tf.keras.layers.Input((400,)),tf.keras.layers.Dense(36,activation="relu"),
       tf.keras.layers.Dense(18,activation="relu"),tf.keras.layers.Dense(2,activation="softmax")])
 model.compile(optimizer=tf.keras.optimizers.Adam(.003),loss="sparse_categorical_crossentropy")
 model.fit(xtr,y[train],epochs=16,batch_size=64,verbose=0,validation_split=.1,shuffle=True)
 def rep():
  for row in xtr[::10]:yield [row[None,:].astype(np.float32)]
 converter=tf.lite.TFLiteConverter.from_keras_model(model)
 converter.optimizations=[tf.lite.Optimize.DEFAULT]
 converter.representative_dataset=rep
 converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
 converter.inference_input_type=tf.int8;converter.inference_output_type=tf.int8
 payload=converter.convert()
 runner=tf.lite.Interpreter(model_content=payload,num_threads=2);runner.allocate_tensors()
 inp,out=runner.get_input_details()[0],runner.get_output_details()[0]
 if inp["dtype"]!=np.int8 or out["dtype"]!=np.int8:raise ValueError("not fully int8")
 scores=[]
 for row in xte:
  scale,zero=inp["quantization"]
  quant=np.clip(np.round(row[None,:]/scale+zero),-128,127).astype(np.int8)
  runner.set_tensor(inp["index"],quant);runner.invoke()
  s,o=out["quantization"]
  scores.append(((runner.get_tensor(out["index"]).astype(np.float32)-o)*s)[0,1])
 scores=np.array(scores)
 pred=(scores>=.5).astype(int)
 f1=float(f1_score(y[test],pred));precision=float(precision_score(y[test],pred))
 recall=float(recall_score(y[test],pred))
 output=Path("build/fasttrack56/TAI-021");output.mkdir(parents=True,exist_ok=True)
 model_file=output/"model_int8.tflite";model_file.write_bytes(payload)
 prep=json.dumps({"mean":mean.tolist(),"std":std.tolist(),
    "features":"log1p STFT 400-sample frame 160 sample hop 40 frequency bins x 10 temporal bins",
    "wav_input":"16kHz mono 1 second PCM16","labels":["stop","go"],
    "source_sha256":source_sha},sort_keys=True,separators=(",",":")).encode()
 (output/"frontend.json").write_bytes(prep)
 report={"model_id":"TAI-021","source_url":URL,"original_dataset_zip_sha256":source_sha,
    "source_archive_bytes":len(data),"original_wav_count":len(y),
    "real_wav_sha256_manifest":hashlib.sha256("".join(sorted(filehashes)).encode()).hexdigest(),
    "train_speakers":len(set(groups[train])),"test_speakers":len(set(groups[test])),
    "speaker_disjoint":True,"train_wav":len(train),"test_wav":len(test),
    "float_original_preprocessed_source_audio":True,"full_int8_cpu_inference":True,
    "model_bytes":len(payload),"frontend_bytes":len(prep),"complete_source_pack_bytes":len(payload)+len(prep),
    "model_sha256":hashlib.sha256(payload).hexdigest(),
    "frontend_sha256":hashlib.sha256(prep).hexdigest(),
    "precision":round(precision,6),"recall":round(recall,6),
    "f1":round(f1,6),"accuracy":round(float(accuracy_score(y[test],pred)),6),
    "confusion_matrix":confusion_matrix(y[test],pred).tolist(),
    "quality_gate_pass":bool(f1>=.85 and recall>=.80 and precision>=.85),
    "E3_promoted":False,
    "scope_limit":"Two English command words go/stop from Google mini Speech Commands; real different source speakers but not real-world always-on far field, no Android/false wakeword per hour/rights"}
 (output/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps({k:report[k] for k in ("model_id","original_wav_count","train_speakers","test_speakers","f1","precision","recall","complete_source_pack_bytes","quality_gate_pass")},sort_keys=True))

if __name__=="__main__":main()

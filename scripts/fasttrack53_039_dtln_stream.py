#!/usr/bin/env python3
"""TAI-039: actual publisher two-stage quantized DTLN on SHA-pinned recorded speech.

Original 512/128 STFT, both recurrent states, noise mixed deterministically.
Only narrow functional evidence; no claim of improved SNR until validated.
"""
import hashlib,io,json,wave
from pathlib import Path
import numpy as np
from tflite_runtime.interpreter import Interpreter
from scripts.fasttrack49_wake_original_frontend import WAV_BASE,WAV_SHA,fetch

ROOT=Path("build/fasttrack53-039")
MODELS=[ROOT/"src/pretrained_model/model_quant_1.tflite",ROOT/"src/pretrained_model/model_quant_2.tflite"]
SHA=["5008c2121dbbf3fedd2a475985dac261a10a1fffc97fbacce6a6da1dc8c7ebf6",
     "a8a18eebb642d589ae006c554d2d1c09ac1c300e45caf1f19c766d3391b762b4"]

def process(s,interp_a,interp_b):
 n=len(s);a=interp_a.get_input_details();ao=interp_a.get_output_details()
 b=interp_b.get_input_details();bo=interp_b.get_output_details()
 if len(a)!=2 or len(ao)!=2 or len(b)!=2 or len(bo)!=2:
  raise ValueError("unexpected two-stage stateful DTLN signatures")
 # DTLN original publisher float32 interfaces; quantized weight-only models
 if any(x["dtype"]!=np.float32 for x in a+b):
  raise ValueError("original example's float32 signal/state interface is not usable")
 state1=np.zeros(a[1]["shape"],dtype=np.float32)
 state2=np.zeros(b[1]["shape"],dtype=np.float32)
 input_buf=np.zeros(512,dtype=np.float32);output_buf=np.zeros(512,dtype=np.float32)
 out=np.zeros(n,dtype=np.float32)
 count=(n-(512-128))//128
 if count<20:raise ValueError("clip too short")
 for i in range(count):
  input_buf[:-128]=input_buf[128:]
  input_buf[-128:]=s[i*128:(i+1)*128]
  fft=np.fft.rfft(input_buf)
  mag=np.abs(fft).reshape(1,1,-1).astype(np.float32)
  interp_a.set_tensor(a[0]["index"],mag)
  interp_a.set_tensor(a[1]["index"],state1)
  interp_a.invoke()
  mask=interp_a.get_tensor(ao[0]["index"])
  state1=interp_a.get_tensor(ao[1]["index"])
  if mask.shape!=mag.shape:raise ValueError("stage 1 mask shape mismatch")
  estimated=np.fft.irfft(mag*mask*np.exp(1j*np.angle(fft).reshape(1,1,-1)),n=512)
  estimated=np.asarray(estimated,dtype=np.float32).reshape(1,1,512)
  interp_b.set_tensor(b[0]["index"],estimated)
  interp_b.set_tensor(b[1]["index"],state2)
  interp_b.invoke()
  block=interp_b.get_tensor(bo[0]["index"]).reshape(-1)
  state2=interp_b.get_tensor(bo[1]["index"])
  output_buf[:-128]=output_buf[128:];output_buf[-128:]=0
  output_buf+=block
  out[i*128:(i+1)*128]=output_buf[:128]
 if not np.isfinite(out).all():raise ValueError("nonfinite original two-stage inference")
 return out,count

def main():
 for file,expected in zip(MODELS,SHA):
  if not file.exists() or hashlib.sha256(file.read_bytes()).hexdigest()!=expected:
   raise ValueError("source-locked publisher model changed")
 interpreters=[Interpreter(model_path=str(file),num_threads=1) for file in MODELS]
 for runner in interpreters:runner.allocate_tensors()
 records=[]
 for name in ("yes_1000ms.wav","no_1000ms.wav","silence_1000ms.wav"):
  raw=fetch(WAV_BASE+name,400000,WAV_SHA[name])
  with wave.open(io.BytesIO(raw)) as w:
   if w.getframerate()!=16000 or w.getnchannels()!=1 or w.getsampwidth()!=2:raise ValueError("invalid wave spec")
   pcm=np.frombuffer(w.readframes(w.getnframes()),dtype="<i2").astype(np.float32)/32768.0
  for noise in (0.0,0.04):
   rng=np.random.default_rng(42)
   sample=np.clip(pcm+rng.standard_normal(len(pcm)).astype(np.float32)*noise,-1,1)
   processed,blocks=process(sample,*interpreters)
   rms_in=float(np.sqrt(np.mean(sample*sample)));rms_out=float(np.sqrt(np.mean(processed*processed)))
   if rms_out>3 or (rms_in>.003 and rms_out<1e-8):raise ValueError("implausible streaming output")
   records.append({"sample":name,"recorded_wav_sha256":WAV_SHA[name],"added_gaussian_std":noise,
                   "blocks":blocks,"input_rms":round(rms_in,7),"output_rms":round(rms_out,7),
                   "output_sha256":hashlib.sha256(processed.astype("<f4").tobytes()).hexdigest()})
 report={"model_id":"TAI-039","publisher_source_commit":"1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc",
         "two_original_quantized_models":[{"bytes":file.stat().st_size,"sha256":sha}
             for file,sha in zip(MODELS,SHA)],
         "combined_model_bytes":sum(file.stat().st_size for file in MODELS),
         "original_two_stage_streaming_inference_tested":True,
         "source_checked_speech_and_silence_cases":records,
         "evidence_level_unchanged":"E0","candidate_E3_scope":"two-stage runnable Linux CPU streaming on 2 spoken words and silence only",
         "actual_noise_reduction_quality_verified":False,
         "runtime_overhead_included":False,"android_tested":False,"commercial_release_approved":False}
 (ROOT/"stream-report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"model":"TAI-039","combined_bytes":report["combined_model_bytes"],"cases":len(records),
                   "first":records[0],"last":records[-1],"promotion":False},sort_keys=True))
if __name__=="__main__":main()

#!/usr/bin/env python3
"""Actual distinct original YAMNet mel-patch INT8, AudioSet cat vs silence.

A true original-source inference experiment on an exact HF revision. The
community model accepts 96x64 log-mel patches, NOT the same waveform graph
as already-E3 TAI-034. A failed class distinction is HOLD, never E3.
"""
import csv
import hashlib
import io
import json
import urllib.request
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft
from huggingface_hub import HfApi, hf_hub_download
from tflite_runtime.interpreter import Interpreter

REPO="chayuto/yamnet-mel-int8-tflm"
SOURCE="https://storage.googleapis.com/audioset/miaow_16k.wav"
SOURCE_SHA="f2a00c3a3e7596f1541c4cbd59d6034a674b76ae9c53c8784882345c044da558"


def exact_original_audio():
    with urllib.request.urlopen(urllib.request.Request(SOURCE,headers={"User-Agent":"TinyAI-Original-YAMNet-INT8/1"}),timeout=60) as res:
        audio=res.read(2_000_001)
    if len(audio)>2_000_000 or hashlib.sha256(audio).hexdigest()!=SOURCE_SHA:
        raise ValueError("Google original cat WAV checksum/size mismatch")
    sr,pcm=wavfile.read(io.BytesIO(audio))
    if sr!=16000 or pcm.ndim!=1 or pcm.dtype!=np.int16:
        raise ValueError("unexpected published mono 16k PCM16")
    return pcm.astype(np.float32)/32768.0,len(audio)


def mel_patch(wave):
    # Google YAMNet frontend: 25ms Hann STFT, 10ms hop, 64 mel bands,
    # 125..7500Hz and log offset .001, output first 96-frame patch.
    sr=16000
    freqs,_,spectrum=stft(wave,fs=sr,nperseg=400,noverlap=240,nfft=512,
                       boundary=None,padded=False)
    spect=np.abs(spectrum).T
    # TF/Slaney-independent standard HTK mel triangles. Frontend fidelity
    # must be validated by semantic positive vs negative before E3.
    def hz_mel(x):return 1127.0*np.log1p(x/700.0)
    def mel_hz(x):return 700.0*np.expm1(x/1127.0)
    edges=mel_hz(np.linspace(hz_mel(125),hz_mel(7500),66))
    filt=np.zeros((len(freqs),64),np.float32)
    for k in range(64):
        lo,mid,hi=edges[k:k+3]
        filt[:,k]=np.maximum(0,np.minimum((freqs-lo)/(mid-lo),(hi-freqs)/(hi-mid)))
    mel=np.log(spect@filt+0.001).astype(np.float32)
    if mel.shape[0]<96:mel=np.pad(mel,((0,96-len(mel)),(0,0)))
    return mel[:96]


def run(output):
    api=HfApi();revision=api.model_info(REPO).sha
    if not isinstance(revision,str) or len(revision)!=40:raise ValueError("HF revision cannot be pinned")
    model_path=Path(hf_hub_download(REPO,"yamnet.tflite",revision=revision))
    csv_path=Path(hf_hub_download(REPO,"yamnet_class_map.csv",revision=revision))
    model=model_path.read_bytes();classes=csv_path.read_bytes()
    size=len(model)+len(classes)
    if size>=10_000_000 or not model:raise ValueError(f"complete pack too big {size}")
    with io.StringIO(classes.decode("utf-8-sig")) as stream:
        mapping=list(csv.DictReader(stream))
    if len(mapping)!=521:raise ValueError(f"YAMNet labels malformed: {len(mapping)}")
    labels=[str(x.get("display_name",x.get("label",""))) for x in mapping]
    if not any("cat"==x.casefold().strip() for x in labels):
        raise ValueError("YAMNet class map missing Cat")
    cat=next(i for i,x in enumerate(labels) if "cat"==x.casefold().strip())
    interp=Interpreter(model_content=model,num_threads=2)
    interp.allocate_tensors()
    inp=interp.get_input_details()[0];out=interp.get_output_details()[0]
    shape=tuple(inp["shape"])
    if inp["dtype"] not in (np.int8,np.uint8) or inp["quantization"][0]<=0:
        raise ValueError("not genuine quantized YAMNet INT8 input")
    if len(shape) not in (3,4) or 96 not in shape or 64 not in shape:
        raise ValueError(f"unexpected mel-patch input {shape}")
    if out["shape"][-1]!=521 or out["dtype"] not in (np.int8,np.uint8):
        raise ValueError("not genuine quantized YAMNet class output")
    original,source_bytes=exact_original_audio()
    scores=[]
    for kind,wave in (("cat",original),("silence",np.zeros_like(original))):
        patch=mel_patch(wave)
        qscale,qzero=inp["quantization"]
        x=np.round(patch/qscale+qzero)
        x=np.clip(x,-128,127).astype(np.int8) if inp["dtype"]==np.int8 else np.clip(x,0,255).astype(np.uint8)
        if shape==(1,96,64):x=x[None,:,:]
        elif shape==(1,96,64,1):x=x[None,:,:,None]
        elif shape==(1,1,96,64):x=x[None,None,:,:]
        else:raise ValueError(f"unknown mel patch layout {shape}")
        interp.set_tensor(inp["index"],x);interp.invoke()
        vals=interp.get_tensor(out["index"]).reshape(-1).astype(np.float32)
        s,z=out["quantization"]
        if s<=0:raise ValueError("INT8 output quantization absent")
        vals=(vals-z)*s
        if not np.all(np.isfinite(vals)):raise ValueError("nonfinite class scores")
        top=np.argsort(vals)[-12:][::-1].tolist()
        scores.append({"kind":kind,"cat_score":round(float(vals[cat]),6),
                       "top12":[{"label":labels[i],"score":round(float(vals[i]),6),"idx":int(i)} for i in top]})
    gate=(scores[0]["cat_score"]>=0.15 and
          scores[0]["cat_score"]-scores[1]["cat_score"]>=0.1)
    report={
      "id":"TAI-007","model_repo":REPO,"hf_revision":revision,
      "model_sha256":hashlib.sha256(model).hexdigest(),"model_bytes":len(model),
      "class_map_sha256":hashlib.sha256(classes).hexdigest(),"class_map_bytes":len(classes),
      "full_original_pack_bytes":size,
      "source_wav_sha256":SOURCE_SHA,"source_wav_bytes":source_bytes,
      "original_cat_and_silence_cpu_inference":True,
      "input_shape":[int(x) for x in shape],"input_dtype":str(inp["dtype"]),
      "output_dtype":str(out["dtype"]),"scores":scores,
      "quality_gate_pass":bool(gate),
      "frontend_accuracy_held_out":False,
      "promotion_authorized":False,
      "limits":"Only original Google Cat WAV vs silence using reconstructed 25ms/10ms mel frontend; not verified identical original TF frontend, no native Android or commercial rights"
    }
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:report[k] for k in ("id","hf_revision","full_original_pack_bytes","quality_gate_pass","scores")},sort_keys=True))
    if not gate:
        print("TAI-007_HOLD: original INT8 CPU inference exists but Cat-versus-silence quality failed. Do NOT promote E3.",flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args().output)

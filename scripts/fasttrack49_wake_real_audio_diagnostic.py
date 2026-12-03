#!/usr/bin/env python3
"""Four separate source-locked wakeword graph experiments with real PCM utterances.

CRITICAL: scipy STFT below is a controlled *proxy* for the original ESPHome
Signal Library / micro_speech frontend, NOT bit-exact and NOT a valid
wakeword accuracy test. This is diagnostic intermediate work, not E3.
"""
import argparse
import hashlib
import io
import json
import urllib.request

from scripts.validate_registry import ROOT

NAMES={"TAI-029":"okay_nabu","TAI-030":"vad",
       "TAI-031":"hey_jarvis","TAI-032":"hey_mycroft"}
REPO="https://raw.githubusercontent.com/tensorflow/tflite-micro/4952ab5ce4a291ec56a8e427b45756590601d4d0/tensorflow/lite/micro/examples/micro_speech/testdata/"
WAVS={"yes":REPO+"yes_1000ms.wav","no":REPO+"no_1000ms.wav",
      "silence":REPO+"silence_1000ms.wav"}


def fetch(url,cap):
    if not (url in WAVS.values() or
            url.startswith("https://raw.githubusercontent.com/esphome/micro-wake-word-models/40ff33f57f8fc6ad71a75ef085abbf742495b225/models/v2/")):
        raise ValueError("unapproved exact source")
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"FastTrack49-Wake-Diagnostic/1.0"}),timeout=45) as f:
        if f.geturl()!=url: raise ValueError("unexpected upstream redirect")
        content=f.read(cap+1)
    if not content or len(content)>cap:
        raise ValueError("original source empty or exceeds bounded read")
    return content


def proxy_features(samples):
    import numpy as np
    from scipy.signal import stft
    # Deliberately named proxy, not the original TFLM Signal Library frontend.
    v=samples.astype(np.float32)/32768.0
    _,_,z=stft(v,fs=16000,nperseg=480,noverlap=320,boundary=None,padded=False)
    power=np.abs(z)**2
    bins=np.array_split(np.arange(power.shape[0]),40)
    band=np.asarray([np.mean(power[k,:],axis=0) for k in bins],dtype=np.float32).T
    band=np.log1p(1000*band)
    return band


def main():
    import numpy as np
    from scipy.io import wavfile
    from tflite_runtime.interpreter import Interpreter
    parser=argparse.ArgumentParser()
    parser.add_argument("--model-id",required=True,choices=sorted(NAMES))
    a=parser.parse_args()
    model=next(m for m in json.loads((ROOT/"registry/MODELS.json").read_text())["models"] if m["id"]==a.model_id)
    stem=NAMES[a.model_id]
    base="https://raw.githubusercontent.com/esphome/micro-wake-word-models/40ff33f57f8fc6ad71a75ef085abbf742495b225/models/v2/"
    data=fetch(base+stem+".tflite",9999999)
    meta=next(f for f in model["source_assets"] if f["path"].endswith(".tflite"))
    if hashlib.sha256(data).hexdigest()!=meta["sha256"] or len(data)!=meta["bytes"]:
        raise ValueError("source-locked model weights changed")
    rt=Interpreter(model_content=data,num_threads=1)
    rt.allocate_tensors()
    ins=rt.get_input_details();outs=rt.get_output_details()
    if not any(tuple(x["shape"])==(1,3,40) for x in ins):
        raise ValueError("expected 3x40 feature input absent")
    observations=[]
    for label,url in WAVS.items():
        wav=fetch(url,999999)
        rate,pcm=wavfile.read(io.BytesIO(wav))
        if rate!=16000 or pcm.ndim!=1 or pcm.dtype!=np.int16:
            raise ValueError("original audio fixture is not 16kHz signed mono")
        feat=proxy_features(pcm)
        # Fresh interpreter per utterance to prevent recurrent state leakage.
        interpreter=Interpreter(model_content=data,num_threads=1)
        interpreter.allocate_tensors()
        inputs=interpreter.get_input_details()
        outputs=interpreter.get_output_details()
        scores=[]
        for start in range(0,feat.shape[0]-2,3):
            block=feat[start:start+3][None,:,:]
            for item in inputs:
                shape=tuple(int(x) for x in item["shape"])
                if shape==(1,3,40):
                    scale,zp=item["quantization"]
                    if not scale: raise ValueError("feature quantization unavailable")
                    val=np.clip(np.rint(block/scale+zp),np.iinfo(item["dtype"]).min,
                                np.iinfo(item["dtype"]).max).astype(item["dtype"])
                else:
                    # Zero initial state, then reinject previously returned state when graph supports it;
                    # specifically do NOT claim equivalence with ESPHome's runtime state.
                    val=np.zeros(shape,dtype=item["dtype"])
                    _,zp=item["quantization"]
                    if np.issubdtype(item["dtype"],np.integer): val.fill(zp)
                interpreter.set_tensor(item["index"],val)
            interpreter.invoke()
            result=[interpreter.get_tensor(o["index"]) for o in outputs]
            if any(not np.isfinite(x.astype(np.float32)).all() for x in result):
                raise ValueError("invalid output")
            scores.append(float(np.max(result[0].astype(np.float32))))
        observations.append({"audio":label,"original_wav_sha256":hashlib.sha256(wav).hexdigest(),
            "rate_hz":rate,"frames":len(scores),"output_max_raw":max(scores) if scores else None,
            "output_min_raw":min(scores) if scores else None})
    print(json.dumps({"id":a.model_id,"model_sha256":meta["sha256"],
       "runtime":"Linux tflite-runtime 2.14.0 + scipy 1.14.1",
       "non_equivalent_frontend":True,
       "not_a_wakeword_or_vad_accuracy_test":True,
       "original_expected_wakeword_present":False,
       "negative_utterance_observations":observations,
       "decision":"E2_HOLD_EXACT_SIGNAL_LIBRARY_AUDIO_FRONTEND_AND_KEYWORD_POSITIVES_REQUIRED",
       "android_tested":False},sort_keys=True),flush=True)
    print("FASTTRACK49_REAL_AUDIO_DIAGNOSTIC_NOT_E3",flush=True)


if __name__=="__main__":
    main()

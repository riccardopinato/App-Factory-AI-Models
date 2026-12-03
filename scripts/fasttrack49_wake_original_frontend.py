#!/usr/bin/env python3
"""FastTrack 4.9: original C microfrontend and stateful microWakeWord inference.

This is NOT the former scipy STFT proxy. Audio from TF Micro official WAV and
labelled, CC-BY-4.0 explicitly synthetic wake-word dataset. Results are source
observations, not a population-wide accuracy or Android certification.
"""
import argparse
import hashlib
import io
import json
import wave
import urllib.request
from collections import deque
from pathlib import Path
from statistics import mean

from scripts.validate_registry import ROOT

NAMES={"TAI-029":("okay_nabu","ok_nabu"),"TAI-030":("vad",None),
       "TAI-031":("hey_jarvis","hey_jarvis"),"TAI-032":("hey_mycroft","hey_mycroft")}
SOURCE_COMMIT="40ff33f57f8fc6ad71a75ef085abbf742495b225"
TFLM_COMMIT="4952ab5ce4a291ec56a8e427b45756590601d4d0"
WAV_BASE=f"https://raw.githubusercontent.com/tensorflow/tflite-micro/{TFLM_COMMIT}/tensorflow/lite/micro/examples/micro_speech/testdata/"
WAV_SHA={
 "yes_1000ms.wav":"b40e137a9d25bbdf135e03fa0f6bff4696d0bfc203aef8bc73b27c9428ba5a92",
 "no_1000ms.wav":"21e2b640385e4a751d480a87ae5a1633a6ff00e838b0e2ad48b22f8034e946d8",
 "silence_1000ms.wav":"b2149db40d58f46ac63a510bd293bb7a9bf9e379429a79e7c5e3a8d66d55e7f0"
}
# After source discovery, use exact pinned upstream synthetic dataset commit
# rather than mutable 'main'. This gate prevents false claims of provenance.
EXPECTED_DATASET_REVISIONS={
 "TAI-029":"ccec0206849aa67808fe644b288ad7317f26cf84",
 "TAI-031":"5783361de5358a19a79395babd7639e83612a136",
 "TAI-032":"026ecd10bb1d7b471b82b56ddf43083a24bf4765",
}
EXPECTED_POSITIVE_SHA={
 "TAI-029":{
  "train/edge-tts-grid/en-GB-MaisieNeural_+0%_+10Hz_0.wav":"8ce59b3395e31e17740ddfcf6e4a8f738ad32a9d599bb2dc0f3074295ffec5cf",
  "train/edge-tts-grid/en-KE-AsiliaNeural_+0%_+10Hz_0.wav":"fe4fae1433cbbc4aa35646c287dda9bb7586371ffa532a4094479f12174be158",
  "train/edge-tts-grid/en-US-AvaNeural_-25%_-10Hz_0.wav":"9fe529ff3fa15dd19068c31778f7fe91bf9a01b3d9ee28647f2979f4fb306877"},
 "TAI-031":{
  "train/edge-tts-grid/en-AU-NatashaNeural_+0%_+0Hz_0.wav":"56234163d7c84db02e7a26653e5c5aace4f116a0a239860d6a5af92d201526db",
  "train/edge-tts-grid/en-PH-JamesNeural_+25%_-10Hz_0.wav":"3c34972845d06fbf6252dab678b4a379f6d1beabb5e0a15731e502a8bc116c58",
  "train/edge-tts-grid/en-ZA-LukeNeural_-25%_-10Hz_2.wav":"994e283614c813a95f882cbfb99f7d5b4b2a802db03d6aa90e13db2f42868200"},
 "TAI-032":{
  "train/edge-tts-2026-09-18/en-AU-NatashaNeural_m12pct_m10Hz_excl.wav":"82c328e13bf823a3f69248af24ee3cd946575137d76cbcdc0c25908935dddddc",
  "train/edge-tts-2026-09-18/en-ZA-LeahNeural_p0pct_m20Hz_plain.wav":"40492168d8c76d5fd3a4fe615eaae78fbb960100e107e2eda53427016361ee18",
  "train/edge-tts-multivoice/feb4f912e31e.wav":"1ff1544c070e0189ced1784520eb5faf5786221693ab7dab96754c3e2dd48f69"},
}


def fetch(url,cap,sha=None):
    if not (url.startswith(f"https://raw.githubusercontent.com/esphome/micro-wake-word-models/{SOURCE_COMMIT}/models/v2/")
            or url in [WAV_BASE+x for x in WAV_SHA]):
        raise ValueError("unapproved official source URL")
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"FastTrack49-ExactWakeFrontend/1.0"}),timeout=55) as resp:
        if resp.geturl()!=url: raise ValueError("source URL redirected")
        payload=resp.read(cap+1)
    if not payload or len(payload)>cap or (sha and hashlib.sha256(payload).hexdigest()!=sha):
        raise ValueError("source size/integrity verification failed")
    return payload


def pcm_from_wav(data):
    import numpy as np
    with wave.open(io.BytesIO(data),"rb") as wav:
        if wav.getnchannels()!=1 or wav.getsampwidth()!=2:
            raise ValueError("require 16bit signed mono WAV")
        rate=wav.getframerate()
        raw=wav.readframes(wav.getnframes())
    samples=np.frombuffer(raw,dtype="<i2").copy()
    if rate==16000: return samples
    if rate not in (24000,48000):
        raise ValueError("refusing unsupported source resample rate")
    from scipy.signal import resample_poly
    import math
    g=math.gcd(rate,16000)
    out=resample_poly(samples.astype(np.float64),16000//g,rate//g)
    return np.clip(np.rint(out),-32768,32767).astype("<i2")


def original_c_features(samples):
    import numpy as np
    from pymicro_features import MicroFrontend
    front=MicroFrontend()
    frames=[]
    payload=samples.tobytes()
    for i in range(0,len(payload)-(len(payload)%320),320):
        result=front.process_samples(payload[i:i+320])
        if result.features:
            values=np.asarray(result.features,dtype=np.float32)
            if values.size!=40: raise AssertionError("wrong original 40-band microfrontend output")
            frames.append(values)
    arr=np.asarray(frames,dtype=np.float32)
    if arr.ndim!=2 or arr.shape[1]!=40 or not np.isfinite(arr).all():
        raise AssertionError("original DSP did not produce finite spectrogram")
    return arr


def infer(model,features,cutoff,window):
    import numpy as np
    from tflite_runtime.interpreter import Interpreter
    runtime=Interpreter(model_content=model,num_threads=1)
    runtime.allocate_tensors()
    inp=runtime.get_input_details()
    out=runtime.get_output_details()
    if len(inp)!=1 or len(out)!=1 or list(inp[0]["shape"])!=[1,3,40]:
        raise AssertionError("expected single state-internal microWakeWord v2 [1,3,40] contract")
    scale,zp=inp[0]["quantization"]
    outscale,outzp=out[0]["quantization"]
    if scale==0 or outscale==0: raise AssertionError("quantization metadata missing")
    if len(features)<6: raise AssertionError("insufficient audio spectrogram")
    probs=[]
    for i in range(0,len(features)-2,3):
        part=features[i:i+3][None,:,:]
        # Exact upstream microwakeword.inference.Model.quantize_input_data:
        # data / input_scale + input_zero_point, then dtype cast (truncation).
        # Do not silently substitute round-to-nearest/clip for publisher semantics.
        v=part/scale+zp
        runtime.set_tensor(inp[0]["index"],v.astype(inp[0]["dtype"]))
        runtime.invoke()
        y=runtime.get_tensor(out[0]["index"])
        value=float((y.reshape(-1)[0].astype(np.float32)-outzp)*outscale)
        if not np.isfinite(value) or value<-.001 or value>1.001:
            raise AssertionError("invalid probability output")
        probs.append(value)
    smooth=[mean(probs[max(0,i-window+1):i+1]) for i in range(window-1,len(probs))]
    return {"frames":len(probs),"max_probability":round(max(probs),6),
            "max_window_mean":round(max(smooth) if smooth else 0.0,6),
            "triggered":bool(smooth and max(smooth)>=cutoff)}


def synthetic_positives(model_id,key,n,expected_revision):
    from huggingface_hub import HfApi,hf_hub_download
    dataset=f"TigreGotico/synthetic-wakeword-{key}"
    api=HfApi()
    info=api.dataset_info(dataset,revision=expected_revision) if expected_revision else api.dataset_info(dataset)
    revision=expected_revision or info.sha
    if info.sha!=revision:
        raise ValueError("source revision resolution differs from locked commit")
    all_paths=api.list_repo_files(dataset,repo_type="dataset",revision=revision)
    eligible=sorted(p for p in all_paths if p.startswith("train/edge-tts-grid/") and p.lower().endswith(".wav"))
    if len(eligible)<n:
        # Some datasets use edge-tts-multivoice rather than grid.
        eligible=sorted(p for p in all_paths if p.startswith("train/edge-tts-") and p.lower().endswith(".wav"))
    if len(eligible)<n:
        raise ValueError(f"{dataset}: no eligible labelled 16-bit PCM WAV positive samples")
    # Spread the picks over the file list to avoid adjacent same-speaker examples.
    pins=EXPECTED_POSITIVE_SHA.get(model_id)
    picks=sorted(pins) if pins else [eligible[i*(len(eligible)-1)//max(n-1,1)] for i in range(n)]
    if pins and (len(pins)!=n or any(p not in all_paths for p in picks)):
        raise ValueError("locked positive fixture set missing in source revision")
    results=[]
    for path in picks:
        file=Path(hf_hub_download(dataset,path,repo_type="dataset",revision=revision))
        data=file.read_bytes()
        if not data or len(data)>1_500_000: raise ValueError("positive WAV exceeds bounded size")
        if pins and hashlib.sha256(data).hexdigest()!=pins[path]:
            raise ValueError("pinned positive audio SHA256 changed")
        results.append((path,data,hashlib.sha256(data).hexdigest()))
    return dataset,revision,results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model-id",required=True,choices=sorted(NAMES))
    parser.add_argument("--discovery",action="store_true",help="measure without E3 claim and discover source revisions")
    parser.add_argument("--require-e3",action="store_true",help="fail if exact frontend cannot separate positive/negative fixtures")
    args=parser.parse_args()
    ident,key=NAMES[args.model_id]
    db=json.loads((ROOT/"registry/MODELS.json").read_text())
    row=next(x for x in db["models"] if x["id"]==args.model_id)
    stem=f"https://raw.githubusercontent.com/esphome/micro-wake-word-models/{SOURCE_COMMIT}/models/v2/{ident}"
    source=row["source_assets"]
    modelmeta=next(x for x in source if x["path"].endswith(".tflite"))
    manifestmeta=next(x for x in source if x["path"].endswith(".json"))
    model=fetch(stem+".tflite",9_999_999,modelmeta["sha256"])
    config=fetch(stem+".json",4096,manifestmeta["sha256"])
    if len(model)!=modelmeta["bytes"] or len(config)!=manifestmeta["bytes"]:
        raise ValueError("original model size mismatch")
    cfg=json.loads(config)["micro"]
    cutoff=float(cfg["probability_cutoff"])
    window=int(cfg["sliding_window_size"])
    negatives=[]
    for label in WAV_SHA:
        raw=fetch(WAV_BASE+label,400000,WAV_SHA[label])
        clip=pcm_from_wav(raw)
        negatives.append((label,raw,clip))
    if args.model_id=="TAI-030":
        positives=[("yes_1000ms.wav",negatives[0][1],WAV_SHA["yes_1000ms.wav"]),
                   ("no_1000ms.wav",negatives[1][1],WAV_SHA["no_1000ms.wav"])]
        neg=[negatives[2]]
        dataset="tensorflow/tflite-micro source real speech"
        revision=TFLM_COMMIT
    else:
        dataset,revision,positives=synthetic_positives(args.model_id,key,3,
                 EXPECTED_DATASET_REVISIONS.get(args.model_id))
        neg=negatives
    checked=[]
    for label,raw,sha in positives:
        if hashlib.sha256(raw).hexdigest()!=sha: raise AssertionError("source data invalid")
        feat=original_c_features(pcm_from_wav(raw))
        v=infer(model,feat,cutoff,window)
        checked.append({"label":label,"source_sha256":sha,"kind":"positive",
                        "source_type":"recorded" if args.model_id=="TAI-030" else "synthetic_TTS",**v})
    for label,raw,clip in neg:
        feat=original_c_features(clip)
        v=infer(model,feat,cutoff,window)
        checked.append({"label":label,"source_sha256":hashlib.sha256(raw).hexdigest(),
                        "kind":"negative_recorded_or_silent",**v})
    positive=[x for x in checked if x["kind"]=="positive"]
    negative=[x for x in checked if x["kind"]!="positive"]
    passed=bool(positive and negative and any(x["triggered"] for x in positive)
                and not any(x["triggered"] for x in negative))
    print(json.dumps({"id":args.model_id,"result":"E3_SCOPED_CANDIDATE" if passed else "E2_HOLD_QUALITY_FAILURE",
         "e3_candidate":passed,"source_model_sha256":modelmeta["sha256"],"frontend":"pymicro-features 2.0.2 upstream original C MicroFrontend, 16kHz mono, 30ms windows, 10ms stride",
         "streaming":"single TFLite interpreter retained through successive 3x40 feature frames; native internal variable state",
         "cutoff":cutoff,"window":window,"dataset":dataset,"dataset_revision":revision,
         "source_positives":"synthetic TTS voice, not natural real speakers" if key else "TFLM actual spoken yes/no",
         "records":checked,"android_tested":False,"general_quality_certified":False},sort_keys=True),flush=True)
    print("FASTTRACK49_C_FRONTEND_STREAMING_RESULT",flush=True)
    if args.require_e3 and not passed:
        raise SystemExit("FAIL_CLOSED_WAVEFORM_OR_WAKEWORD_GATE: E3 not supported")


if __name__=="__main__":
    main()

#!/usr/bin/env python3
"""FastTrack 5.0 — six ACTUAL independent source/CPU experiments.

One lane per GitHub Actions runner. Every observation is bounded, logs source
hash, runtime and limitations. No automatic E-grade or legal promotion.
"""
import argparse
import hashlib
import io
import json
import os
import pathlib
import tarfile
import tempfile
import urllib.request
from urllib.parse import urlparse

from scripts.fasttrack50_functional_lanes import LANES
from scripts.validate_registry import ROOT, MAX_BYTES

POSE_URL="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
POSE_SHA="59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
POSE_BYTES=5777746
OCR_SHA="830ea228e20c2b30c4db9666066c48512f67a63f5b1a32d0d33dc9170040ce7d"
OCR_EXTRACTED_BYTES=10966951
MOVIE_SHA="a41211ae685019137410268134db6a1a14428c89b671eb83056151a878539008"
SENSOR_SHA="59db4f1d9c34c58136d89e5a006ec190dcea19e9dbea74f6b3b0c6f22a44d183"
PORTRAIT_URL="https://storage.googleapis.com/mediapipe-assets/portrait.jpg"
PORTRAIT_SHA="a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e"
PERSON_URL="https://images.pexels.com/photos/4384679/pexels-photo-4384679.jpeg"
PERSON_SHA="4dbdf2f342597a2415c96e82052217e083e61d72500c711b2cd0eebaeb8a58c6"
OCR_URL="https://paddleocr.bj.bcebos.com/PP-OCRv4/chinese/ch_PP-OCRv4_rec_infer.tar"
TINY_REPO="roneneldan/TinyStories-1M"
TINY_REV="31b56c644cc4c1a22fab966be0dff14c8e997b2f"
SENSOR_REPO="jackquill/ai4i-predictive-maintenance"
SENSOR_REV="39c054c6c16d49575d130280624a9b5905901148"
SENSOR_URL=f"https://raw.githubusercontent.com/{SENSOR_REPO}/{SENSOR_REV}/data/ai4i2020.csv"
MOVIE_REV="550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
MOVIE_URL=f"https://raw.githubusercontent.com/nltk/nltk_data/{MOVIE_REV}/packages/corpora/movie_reviews.zip"


def fetch(url,cap):
    allowed={
        POSE_URL,PORTRAIT_URL,PERSON_URL,OCR_URL,SENSOR_URL,MOVIE_URL,
        f"https://huggingface.co/api/models/{TINY_REPO}/revision/{TINY_REV}?blobs=true",
    }
    if url not in allowed: raise ValueError("unapproved source URL "+url)
    if not url.startswith("https://"): raise ValueError("HTTPS required")
    req=urllib.request.Request(url,headers={"User-Agent":"FastTrack50-Source-RealExperiment/1.0"})
    with urllib.request.urlopen(req,timeout=110) as response:
        resolved=response.geturl()
        host=urlparse(resolved).hostname
        if host not in {
            "storage.googleapis.com","images.pexels.com","paddleocr.bj.bcebos.com",
            "raw.githubusercontent.com","huggingface.co",
        }:
            raise ValueError("unknown source redirection "+str(host))
        payload=response.read(cap+1)
    if len(payload)==0 or len(payload)>cap: raise ValueError("source empty/over size cap")
    return payload


def identity(payload):
    return {"bytes":len(payload),"sha256":hashlib.sha256(payload).hexdigest()}


def model_row(model_id):
    d=json.loads((ROOT/"registry/MODELS.json").read_text(encoding="utf-8"))
    row=next(x for x in d["models"] if x["id"]==model_id)
    if row["evidence_level"] not in (("E0","E3") if model_id in ("TAI-048","TAI-025","TAI-016","TAI-017","TAI-012","TAI-018","TAI-019","TAI-021","TAI-023") else ("E0","E2")):
        raise ValueError("Do not reassign existing graded models via experimental source lane")
    return row


def vision():
    """Publisher real pose bundle + 2 original photos + blank, not benchmark ground truth."""
    model_row("TAI-048")
    import mediapipe as mp
    import numpy as np
    from PIL import Image
    model=fetch(POSE_URL,7_000_000)
    if identity(model)!={"bytes":POSE_BYTES,"sha256":POSE_SHA}:
        raise AssertionError("pose source publisher bytes drift")
    opts=mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=2,
    )
    samples=[]
    with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as runtime:
        for name,url,sha in (("person",PERSON_URL,PERSON_SHA),
                             ("portrait",PORTRAIT_URL,PORTRAIT_SHA)):
            raw=fetch(url,5_000_000)
            if identity(raw)["sha256"]!=sha: raise AssertionError("image source changed")
            img=np.array(Image.open(io.BytesIO(raw)).convert("RGB"),dtype=np.uint8)
            result=runtime.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(img)))
            samples.append({"type":name,"sample_sha256":sha,
                            "detected_poses":len(result.pose_landmarks),
                            "landmarks_per_pose":[len(x) for x in result.pose_landmarks]})
        blank=np.full((384,384,3),255,dtype=np.uint8)
        out=runtime.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=blank))
        samples.append({"type":"blank","sample_sha256":hashlib.sha256(blank.tobytes()).hexdigest(),
                        "detected_poses":len(out.pose_landmarks)})
    if any(n!=33 for item in samples for n in item.get("landmarks_per_pose",[])):
        raise AssertionError("unexpected pose schema")
    return {"model_id":"TAI-048","observed":"ACTUAL_ORIGINAL_MEDIAPIPE_CPU_INFERENCE",
            "model_source":identity(model),"samples":samples,
            "positive_seen":samples[0]["detected_poses"]>0,
            "negative_clean":samples[-1]["detected_poses"]==0,
            "candidate_grade":"E0_HOLD_PUBLISHER_REAL_INFERENCE_SOURCE_PIN_AND_QUALITY_REVIEW",
            "limitations":"2 real photos and one blank, not independent labelled pose annotations or Android"}


def audio():
    """Original E2 microWakeWord VAD vs recorded speech/silence under controlled gain."""
    model_row("TAI-030")
    import numpy as np
    from scripts.fasttrack49_wake_original_frontend import (
        SOURCE_COMMIT,WAV_BASE,WAV_SHA,NAMES,fetch as original_fetch,pcm_from_wav,
        original_c_features,infer,
    )
    base=f"https://raw.githubusercontent.com/esphome/micro-wake-word-models/{SOURCE_COMMIT}/models/v2/vad"
    src=original_fetch(base+".tflite",200000)
    meta=model_row("TAI-030")["source_assets"][0]
    if identity(src)["sha256"]!=meta["sha256"] or len(src)!=meta["bytes"]:
        raise AssertionError("locked VAD model source mismatch")
    out=[]
    for label,sha in WAV_SHA.items():
        raw=original_fetch(WAV_BASE+label,400000,sha)
        samples=pcm_from_wav(raw)
        for gain in (1.0,0.5,0.25):
            changed=np.clip(samples.astype(np.float32)*gain,-32768,32767).astype(np.int16)
            features=original_c_features(changed)
            values=infer(src,features,0.5,5)
            out.append({"sample":label,"source_sha256":sha,"gain":gain,
                        "expected":"no_activity" if label.startswith("silence") else "speech",
                        **values})
    speech=[x for x in out if x["expected"]=="speech"]
    silence=[x for x in out if x["expected"]=="no_activity"]
    failures=[x for x in out if x["triggered"] != (x["expected"]=="speech")]
    return {"model_id":"TAI-030","observed":"ACTUAL_PINNED_SOURCE_STREAMING_VAD_INFERENCE",
       "model_sha256":meta["sha256"],"frontend":"pymicro-features 2.0.2 original C DSP",
       "samples":out,"observations":len(out),"speech_triggered":sum(x["triggered"] for x in speech),
       "speech_total":len(speech),"silence_correct":sum(not x["triggered"] for x in silence),
       "silence_total":len(silence),"failures":len(failures),
       "candidate_grade":"E2_HOLD" if failures else "E2_HOLD_MORE_INDEPENDENT_AUDIO_REQUIRED",
       "limitations":"original TFLM yes/no/silence only, gain variants correlated; no natural independent VAD corpus"}


def text():
    """Train a real quantized fastText classifier on 2,000 real IMDb reviews.

    Original labelled NLTK corpus at a pinned source revision. Newly trained
    local weights != an original publisher checkpoint, so E0 remains E0.
    """
    model_row("TAI-025")
    import fasttext
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score,f1_score
    raw=fetch(MOVIE_URL,10_000_000)
    if identity(raw)["sha256"]!=MOVIE_SHA: raise AssertionError("NLTK movie review original source changed")
    with tempfile.TemporaryDirectory() as work:
        import zipfile
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            files=sorted(p for p in z.namelist()
                         if p.startswith("movie_reviews/") and
                         ("/pos/" in p or "/neg/" in p) and p.endswith(".txt"))
            if len(files)!=2000: raise AssertionError("expected exactly 2000 original IMDb-labelled docs")
            examples=[]
            for path in files:
                label="__label__pos" if "/pos/" in path else "__label__neg"
                payload=z.read(path)
                review=payload.decode("utf-8",errors="replace").replace("\n"," ").replace("\r"," ")
                examples.append((label,review))
        train,test=train_test_split(examples,test_size=0.25,random_state=49,
                                   stratify=[label for label,_ in examples])
        path=pathlib.Path(work)/"train.txt"
        path.write_text("\n".join(f"{lab} {txt}" for lab,txt in train)+"\n",encoding="utf-8")
        ft=fasttext.train_supervised(input=str(path),lr=0.5,epoch=15,
                                     wordNgrams=2,dim=24,minCount=2,thread=2,verbose=0)
        before=pathlib.Path(work)/"uncompressed.bin"
        ft.save_model(str(before))
        baseline=before.stat().st_size
        # Original fastText supervised compression path with supervised retraining.
        ft.quantize(input=str(path),qnorm=True,retrain=True,cutoff=30000,dsub=2,verbose=0)
        after=pathlib.Path(work)/"quantized.ftz"
        ft.save_model(str(after))
        predicted=[ft.predict(review.replace("\n"," "))[0][0] for _,review in test]
        labels=[lab for lab,_ in test]
        accuracy=float(accuracy_score(labels,predicted))
        f1=float(f1_score(labels,predicted,pos_label="__label__pos"))
        return {"model_id":"TAI-025","observed":"REAL_FASTTEXT_SUPERVISED_QUANTIZED_TRAINING_AND_TEST",
                "source_data":identity(raw),"source_revision":MOVIE_REV,
                "total_labeled_reviews":len(examples),"train":len(train),"held_out":len(test),
                "accuracy":round(accuracy,5),"f1_positive":round(f1,5),
                "trained_uncompressed_bytes":baseline,"trained_ftz_bytes":after.stat().st_size,
                "ftz_under_10mb":after.stat().st_size<MAX_BYTES,
                "candidate_grade":"E0_CUSTOM_FIT_EXPERIMENT_NOT_SOURCE_CHECKPOINT",
                "limitations":"Task-specific locally trained model, not publisher pre-trained fastText compressed sentiment checkpoint, no general-domain or Android test"}


def ocr():
    """Publisher's full PP-OCRv4 Chinese recognizer archive, exact pack inventory.

    Avoid claiming TAI-037 English E3 implies multilingual PP-OCRv4 E3.
    """
    model_row("TAI-028")
    archive=fetch(OCR_URL,30_000_000)
    if identity(archive)["sha256"]!=OCR_SHA: raise AssertionError("Paddle original OCR source changed")
    members=[]
    with tarfile.open(fileobj=io.BytesIO(archive),mode="r:*") as t:
        for member in t.getmembers():
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError("untrusted archive links/devices")
            if not member.isfile(): continue
            if member.size>30_000_000 or member.size<0:
                raise ValueError("unbounded source member")
            if pathlib.PurePosixPath(member.name).is_absolute() or ".." in pathlib.PurePosixPath(member.name).parts:
                raise ValueError("unsafe archive member path")
            opened=t.extractfile(member)
            if opened is None: raise ValueError("missing model archive data")
            data=opened.read(member.size+1)
            if len(data)!=member.size: raise ValueError("truncated/extra member")
            members.append({"path":member.name,"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()})
    if not members: raise AssertionError("official PaddleOCR recognizer empty")
    total=sum(x["bytes"] for x in members)
    if total!=OCR_EXTRACTED_BYTES: raise AssertionError("Paddle model members/size drift")
    has_model=any("inference" in m["path"] and m["bytes"]>1000 for m in members)
    if not has_model: raise AssertionError("expected inference files absent")
    return {"model_id":"TAI-028","observed":"ORIGINAL_PP_OCRV4_RECOGNIZER_FULL_PUBLISHER_PACK_INSPECTION",
            "source_url":OCR_URL,"tar":identity(archive),
            "extracted_files":members,"full_pack_bytes_excluding_external_runtime_or_dict":total,
            "weights_plus_runtime_under_10mb_verified":False,
            "model_files_under_10mb":total<MAX_BYTES,
            "candidate_grade":"E0_HOLD_NO_ACTUAL_TEXT_INFERENCE_OR_COMPLETE_RUNTIME",
            "limitations":"Archive binary measured, not character decoding, dictionary pack, multilingual accuracy, license or Android"}


def generative():
    """Authenticated exact-revision TinyStories model metadata + total weights/tokenizer budget."""
    model_row("TAI-016")
    url=f"https://huggingface.co/api/models/{TINY_REPO}/revision/{TINY_REV}?blobs=true"
    meta=json.loads(fetch(url,500000))
    if meta.get("sha")!=TINY_REV:
        raise ValueError("Hugging Face source revision not exact")
    siblings=meta.get("siblings") or []
    artifacts=[{"name":x["rfilename"],"bytes":x.get("size"),
                "lfs_sha256":(x.get("lfs") or {}).get("sha256")} for x in siblings]
    # Do not infer missing blob bytes as 0 or count both .bin/.safetensors.
    weights=[x for x in artifacts if x["name"] in ("pytorch_model.bin","model.safetensors")]
    tokenizer=[x for x in artifacts if x["name"] in ("tokenizer.json","tokenizer_config.json","vocab.json","merges.txt","config.json","special_tokens_map.json")]
    if not weights: raise AssertionError("publisher TinyStories 1M checkpoint absent")
    unknown=[x["name"] for x in weights+tokenizer if type(x["bytes"]) is not int]
    total=sum(x["bytes"] for x in weights[:1]+tokenizer if type(x["bytes"]) is int)
    return {"model_id":"TAI-016","observed":"PINNED_HF_SOURCE_CHECKPOINT_TOKENIZER_INVENTORY",
        "model_id_hf":TINY_REPO,"revision":TINY_REV,
        "files":artifacts,"weights_reported":weights,
        "complete_pack_bytes_lower_bound":total,
        "unknown_member_sizes":unknown,
        "complete_pack_under_10mb_verified":not unknown and total<MAX_BYTES,
        "candidate_grade":"E0_HOLD_NOT_QUANTIZED_OR_RUNTIME_TESTED",
        "limitations":"original publisher float checkpoint metadata only; no quantized candidate, no inference, tokenizer cross-pack license or Android testing"}


def sensor():
    """Actual reproducible XGBoost held-out machine failure baseline.

    AI4I is a SYNTHETIC industry-maintenance dataset, not phone battery telemetry.
    No leakage from failure reason flags TWF/HDF/PWF/OSF/RNF or identifiers.
    """
    model_row("TAI-018")
    import numpy as np
    import pandas as pd
    import xgboost as xgb
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import average_precision_score,roc_auc_score,precision_score,recall_score,f1_score
    raw=fetch(SENSOR_URL,2_000_000)
    if identity(raw)["sha256"]!=SENSOR_SHA: raise AssertionError("original AI4I source changed")
    df=pd.read_csv(io.BytesIO(raw))
    cols=["Air temperature [K]","Process temperature [K]","Rotational speed [rpm]","Torque [Nm]","Tool wear [min]"]
    required=set(cols+["Type","Machine failure"])
    if not required<=set(df.columns) or len(df)!=10000:
        raise AssertionError("AI4I source schema or rows drift")
    X=df[cols].astype("float32").copy()
    X.columns=["air_temp_K","process_temp_K","rotational_speed_rpm","torque_Nm","tool_wear_min"]
    X["Type_L"]= (df["Type"]=="L").astype("float32")
    X["Type_M"]= (df["Type"]=="M").astype("float32")
    X["Type_H"]= (df["Type"]=="H").astype("float32")
    y=df["Machine failure"].astype(int)
    if y.sum()<250 or y.sum()>400: raise AssertionError("failure target distribution changed")
    xtr,xte,ytr,yte=train_test_split(X,y,test_size=.20,random_state=49,stratify=y)
    model=xgb.XGBClassifier(n_estimators=90,max_depth=3,learning_rate=.08,
        subsample=.9,colsample_bytree=.9,objective="binary:logistic",
        scale_pos_weight=float((len(ytr)-ytr.sum())/ytr.sum()),n_jobs=2,random_state=49)
    model.fit(xtr,ytr)
    probs=model.predict_proba(xte)[:,1]
    pred=(probs>=.5).astype(int)
    pack=model.get_booster().save_raw()
    return {"model_id":"TAI-018","observed":"REAL_XGBOOST_CPU_TRAINING_ON_MACHINE_FAILURE_DATA",
       "source_repo":SENSOR_REPO,"source_revision":SENSOR_REV,"source_dataset_sha256":hashlib.sha256(raw).hexdigest(),
       "dataset_rows":len(df),"test_rows":len(yte),"positive_train":int(ytr.sum()),"positive_test":int(yte.sum()),
       "features":list(X.columns),"source_dataset_is_synthetic":True,
       "average_precision":round(float(average_precision_score(yte,probs)),6),
       "roc_auc":round(float(roc_auc_score(yte,probs)),6),
       "precision_at_0_5":round(float(precision_score(yte,pred,zero_division=0)),6),
       "recall_at_0_5":round(float(recall_score(yte,pred,zero_division=0)),6),
       "f1_at_0_5":round(float(f1_score(yte,pred,zero_division=0)),6),
       "trained_booster_bytes":len(pack),"under_10mb_without_runtime":len(pack)<MAX_BYTES,
       "candidate_grade":"E0_HOLD_NOT_APP_TASK_SPECIFIC_OR_SOURCE_PROVEN_CHECKPOINT",
       "limitations":"Training on synthetic industrial AI4I data, not Battery Guard phone sensors; no data provenance review, app validation, serialized full runtime size or Android"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lane",required=True,choices=LANES)
    p.add_argument("--output-dir",default="build/fasttrack50-real")
    o=p.parse_args()
    action={"vision":vision,"audio":audio,"text":text,"ocr":ocr,
            "generative":generative,"sensor":sensor}[o.lane]
    report=action()
    report.update({"schema_version":1,"wave":"fasttrack50-real-parallel-batch01","lane":o.lane,
        "stage_promotion_applied":False,"android_device_tested":False,
        "commercial_release_approved":False})
    dest=pathlib.Path(o.output_dir)
    dest.mkdir(parents=True,exist_ok=True)
    (dest/(o.lane+".json")).write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(report,sort_keys=True),flush=True)
    print("FASTTRACK50_REAL_FUNCTIONAL_EXPERIMENT_COMPLETED_NO_AUTOPROMOTION",flush=True)


if __name__=="__main__":
    main()

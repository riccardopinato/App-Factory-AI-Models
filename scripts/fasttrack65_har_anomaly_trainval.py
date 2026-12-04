#!/usr/bin/env python3
"""Source-trained TAI-020 genuine subject-separated UCI HAR anomaly autoencoder.

Two variants trained in independently scheduled jobs. Threshold/architecture
selection is done ONLY with official UCI TRAIN subjects (disjoint validation
subjects). Official UCI TEST (nine subjects) must remain strictly blinded
until a single final integer-quantized candidate is frozen.
Prior FastTrack 5.6 failed with anomalous recall 0.833129. No test tuning.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score,recall_score,precision_score
from scripts.fasttrack56_har_int8 import extract,collect

TRAIN_SUBJECT_SEED=20261204
CANDIDATE_QUANTILES=(0.80,0.85,0.90,0.925,0.95,0.975)
GATE={"f1":0.85,"recall":0.85,"normal_false_alarm_max":0.20}
MAX_BYTES=10_000_000


def train_and_score(variant):
 import tensorflow as tf
 tf.keras.utils.set_random_seed(147 if variant=="compact" else 347)
 tf.config.threading.set_intra_op_parallelism_threads(2)
 (tr,train_labels,train_subjects),(te,test_labels,test_subjects),source=extract()
 rng=np.random.default_rng(TRAIN_SUBJECT_SEED)
 subjects=np.array(sorted(set(train_subjects)))
 rng.shuffle(subjects)
 valid_subjects=set(subjects[:6].tolist())
 fit_subjects=set(subjects[6:].tolist())
 assert not valid_subjects & fit_subjects
 assert not set(test_subjects) & set(train_subjects)
 fit_mask=np.isin(train_subjects,list(fit_subjects))
 val_mask=np.isin(train_subjects,list(valid_subjects))
 normal_fit=fit_mask & (train_labels==0)
 if normal_fit.sum()<700 or not np.any(val_mask & (train_labels==0)):
  raise ValueError("not enough train-only WALKING recordings for subject-disjoint validation")

 # Standardization fit exclusively on normal WALKING in TRAIN subjects.
 scaler=StandardScaler().fit(tr[normal_fit])
 def preprocess(x):return np.clip(scaler.transform(x),-7,7).astype(np.float32)
 x_fit=preprocess(tr[normal_fit])
 x_val=preprocess(tr[val_mask])
 y_val=(train_labels[val_mask]!=0)
 x_test=preprocess(te)
 y_test=(test_labels!=0)
 # Never fit anomaly examples to the unsupervised reconstruction model.
 if variant=="compact":units=(48,16,48);epochs=22
 else:units=(96,24,96);epochs=24
 model=tf.keras.Sequential([
   tf.keras.layers.Input((561,)),
   tf.keras.layers.Dense(units[0],activation="relu"),
   tf.keras.layers.Dense(units[1],activation="relu"),
   tf.keras.layers.Dense(units[2],activation="relu"),
   tf.keras.layers.Dense(561)])
 model.compile(optimizer=tf.keras.optimizers.Adam(.0015),loss="mse")
 model.fit(x_fit,x_fit,epochs=epochs,batch_size=64,verbose=0,
           validation_split=.1,shuffle=True)
 def representative():
  for x in x_fit[::max(1,len(x_fit)//120)]:yield [x[None,:]]
 converter=tf.lite.TFLiteConverter.from_keras_model(model)
 converter.optimizations=[tf.lite.Optimize.DEFAULT]
 converter.representative_dataset=representative
 converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
 converter.inference_input_type=tf.int8
 converter.inference_output_type=tf.int8
 model_blob=converter.convert()
 if not model_blob:raise ValueError("no original quantized TFLite generated")
 # Real native 8-bit CPU inference on train-subject-disjoint validation.
 val_decoded=collect(model_blob,x_val)
 val_errors=np.mean((x_val-val_decoded)**2,axis=1)
 val_normal=val_errors[~y_val]
 candidates=[]
 for q in CANDIDATE_QUANTILES:
  t=float(np.quantile(val_normal,q))
  pred=val_errors>t
  normal_fpr=float(np.mean(pred[~y_val]))
  recall=float(recall_score(y_val,pred,zero_division=0))
  f1=float(f1_score(y_val,pred,zero_division=0))
  candidates.append({"quantile":q,"threshold":t,"val_normal_fpr":normal_fpr,
                     "val_recall":recall,"val_binary_f1":f1})
 # Source TRAIN-only selection rule, fixed *before* opening official TEST.
 # Select among acceptable false alarm training-validation candidates.
 allowed=[v for v in candidates if v["val_normal_fpr"]<=0.18]
 if not allowed:raise ValueError("No validation-only acceptably low FPR threshold")
 selected=sorted(allowed,key=lambda x:(x["val_binary_f1"],x["val_recall"],-x["val_normal_fpr"]),reverse=True)[0]
 # Freeze threshold and model bytes BEFORE opening official test labels.
 threshold=selected["threshold"]
 reconstructed=collect(model_blob,x_test)
 anomaly_error=np.mean((x_test-reconstructed)**2,axis=1)
 predicted=anomaly_error>threshold
 metrics={"binary_f1":round(float(f1_score(y_test,predicted)),6),
          "anomaly_precision":round(float(precision_score(y_test,predicted)),6),
          "anomaly_recall":round(float(recall_score(y_test,predicted)),6),
          "normal_false_alarm_rate":round(float(np.mean(predicted[~y_test])),6),
          "test_normal":int(sum(~y_test)),"test_anomaly":int(sum(y_test))}
 accepted=(metrics["binary_f1"]>=GATE["f1"] and
           metrics["anomaly_recall"]>=GATE["recall"] and
           metrics["normal_false_alarm_rate"]<=GATE["normal_false_alarm_max"])
 preprocess_manifest={"feature_count":561,"source":"UCI HAR 240",
          "original_archive_sha256":source["original_archive_sha256"],
          "train_only_NORMAL_WALKING_mean":scaler.mean_.tolist(),
          "train_only_NORMAL_WALKING_scale":scaler.scale_.tolist(),
          "clip":7.0,"threshold":threshold,"val_selected_quantile":selected["quantile"],
          "task":"Walking normal; five other daily activities are experimental anomalies",
          "architecture":list(units),"variant":variant}
 manifest=json.dumps(preprocess_manifest,separators=(",",":"),sort_keys=True).encode()
 pack=len(model_blob)+len(manifest)
 accepted=accepted and pack<MAX_BYTES
 root=Path("build/fasttrack65")/variant
 root.mkdir(parents=True,exist_ok=True)
 (root/"model_int8.tflite").write_bytes(model_blob)
 (root/"preprocess.json").write_bytes(manifest)
 proof={"model_id":"TAI-020","variant":variant,"source":source,
        "train_only_model_subject_ids":sorted(fit_subjects),
        "train_only_tuning_subject_ids":sorted(valid_subjects),
        "official_untouched_TEST_subject_ids":sorted(set(test_subjects).difference(set(train_subjects))),
        "trained_only_on_normal_class":"WALKING",
        "original_official_test_rows":len(te),"original_train_rows":len(tr),
        "validation_subjects_disjoint_from_fit":True,
        "test_subjects_disjoint_from_any_train":True,
        "selected_threshold_FROM_TRAIN_ONLY":selected,
        "threshold_candidate_quantiles":list(CANDIDATE_QUANTILES),
        "train_validation_candidates":candidates,
        "model_tflite_bytes":len(model_blob),
        "model_tflite_sha256":hashlib.sha256(model_blob).hexdigest(),
        "manifest_bytes":len(manifest),"manifest_sha256":hashlib.sha256(manifest).hexdigest(),
        "full_pack_bytes":pack,"quality_requirements":GATE,
        "official_unseen_subject_holdout_metrics":metrics,
        "real_8bit_CPU_inference":True,"quality_gate_pass":bool(accepted),
        "E3_promoted":False,"android_device_tested":False,
        "commercial_rights_approved":False,
        "limits":"Only HAR original 561 offline extracted features, walking-vs-other activity anomaly, NOT raw sensor pipeline or fall detection, exact pack is model+scaler only, no phone Android testing"}
 (root/"report.json").write_text(json.dumps(proof,indent=2,sort_keys=True)+"\n")
 print(json.dumps({k:proof[k] for k in (
  "model_id","variant","model_tflite_bytes","model_tflite_sha256",
  "manifest_sha256","full_pack_bytes","selected_threshold_FROM_TRAIN_ONLY",
  "official_unseen_subject_holdout_metrics","quality_gate_pass")},sort_keys=True),flush=True)
 if not accepted:print(f"TAI-020 HOLD: {variant} original test failed fixed quality gate",flush=True)


def main():
 parser=argparse.ArgumentParser()
 parser.add_argument("--variant",choices=["compact","wide"],required=True)
 train_and_score(parser.parse_args().variant)
if __name__=="__main__":main()

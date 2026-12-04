#!/usr/bin/env python3
"""Real original UCI HAR walking-only INT8 autoencoder; TRAIN-subject calibration only."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score,recall_score,precision_score
from scripts.fasttrack56_har_int8 import extract,collect
Q=(.80,.85,.90,.925,.95,.975)

def main(variant):
 import tensorflow as tf
 tf.keras.utils.set_random_seed(147 if variant=="compact" else 347)
 tf.config.threading.set_intra_op_parallelism_threads(2)
 (tr,train_y,train_subjects),(te,test_y,test_subjects),source=extract()
 subjects=np.array(sorted(set(train_subjects)))
 np.random.default_rng(20261204).shuffle(subjects)
 valid_ids=set(subjects[:6].tolist());fit_ids=set(subjects[6:].tolist())
 assert not valid_ids&fit_ids and not set(train_subjects)&set(test_subjects)
 fit_mask=np.isin(train_subjects,list(fit_ids))
 val_mask=np.isin(train_subjects,list(valid_ids))
 fit_normal=fit_mask&(train_y==0)
 scaler=StandardScaler().fit(tr[fit_normal])
 preprocess=lambda x:np.clip(scaler.transform(x),-7,7).astype(np.float32)
 x_fit=preprocess(tr[fit_normal]);x_val=preprocess(tr[val_mask])
 y_val=train_y[val_mask]!=0
 widths=(48,16,48) if variant=="compact" else (96,24,96)
 model=tf.keras.Sequential([tf.keras.layers.Input((561,)),
  tf.keras.layers.Dense(widths[0],activation="relu"),
  tf.keras.layers.Dense(widths[1],activation="relu"),
  tf.keras.layers.Dense(widths[2],activation="relu"),tf.keras.layers.Dense(561)])
 model.compile(optimizer=tf.keras.optimizers.Adam(.0015),loss="mse")
 model.fit(x_fit,x_fit,epochs=22 if variant=="compact" else 24,
           batch_size=64,validation_split=.1,verbose=0,shuffle=True)
 def rep():
  for x in x_fit[::max(1,len(x_fit)//120)]:yield [x[None,:]]
 cv=tf.lite.TFLiteConverter.from_keras_model(model)
 cv.optimizations=[tf.lite.Optimize.DEFAULT]
 cv.representative_dataset=rep
 cv.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
 cv.inference_input_type=tf.int8;cv.inference_output_type=tf.int8
 weights=cv.convert()
 e=np.mean((x_val-collect(weights,x_val))**2,axis=1)
 options=[]
 for q in Q:
  threshold=float(np.quantile(e[~y_val],q))
  pred=e>threshold
  options.append({"q":q,"threshold":threshold,
    "validation_false_positive_rate":float(np.mean(pred[~y_val])),
    "validation_recall":float(recall_score(y_val,pred)),
    "validation_f1":float(f1_score(y_val,pred))})
 allowed=[x for x in options if x["validation_false_positive_rate"]<=.18]
 if not allowed:raise ValueError("No acceptable threshold on training-subject validation")
 selected=max(allowed,key=lambda x:(x["validation_f1"],x["validation_recall"],-x["validation_false_positive_rate"]))
 # Official original TEST subjects touched ONLY after threshold/model are fixed.
 xte=preprocess(te);yte=test_y!=0
 pred=np.mean((xte-collect(weights,xte))**2,axis=1)>selected["threshold"]
 metrics={"binary_f1":round(float(f1_score(yte,pred)),6),
  "anomaly_recall":round(float(recall_score(yte,pred)),6),
  "anomaly_precision":round(float(precision_score(yte,pred)),6),
  "normal_false_alarm_rate":round(float(np.mean(pred[~yte])),6)}
 manifest=json.dumps({"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),
   "clip":7.0,"normal_label":"WALKING","other_labels_are_anomalies":True,
   "threshold":selected["threshold"],"variant":variant,
   "source_original_sha256":source["original_archive_sha256"]},sort_keys=True,separators=(",",":")).encode()
 root=Path("build/fasttrack65")/variant;root.mkdir(parents=True,exist_ok=True)
 (root/"model_int8.tflite").write_bytes(weights);(root/"preprocess.json").write_bytes(manifest)
 pass_gate=metrics["binary_f1"]>=.85 and metrics["anomaly_recall"]>=.85 and metrics["normal_false_alarm_rate"]<=.20 and len(weights)+len(manifest)<10_000_000
 report={"id":"TAI-020","variant":variant,"source":source,
  "subject_train_ids":sorted(int(x) for x in fit_ids),"subject_train_validation_ids":sorted(int(x) for x in valid_ids),
  "subject_test_ids":sorted(int(x) for x in set(test_subjects)),
  "architecture_widths":widths,"validation_threshold_options":options,
  "chosen_threshold_from_training_subjects_only":selected,
  "holdout_test_subject_disjoint":True,"test_metrics":metrics,
  "model_bytes":len(weights),"model_sha256":hashlib.sha256(weights).hexdigest(),
  "preprocess_bytes":len(manifest),"preprocess_sha256":hashlib.sha256(manifest).hexdigest(),
  "full_pack_bytes":len(weights)+len(manifest),
  "fully_int8_CPU_real_inference":True,"quality_gate_pass":bool(pass_gate),
  "E3_promoted":False,"android_device_tested":False,
  "limits":"Only official UCI HAR offline 561 features, walking normal vs five other activities; no raw live mobile sensors, falls, Android, full runtime or commercial rights."}
 (root/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps({k:report[k] for k in ("id","variant","model_sha256","full_pack_bytes","chosen_threshold_from_training_subjects_only","test_metrics","quality_gate_pass")},sort_keys=True),flush=True)
 if not pass_gate:print("TAI-020 HOLD: fixed unseen-subject quality gate failed",flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--variant",choices=("compact","wide"),required=True)
 main(p.parse_args().variant)

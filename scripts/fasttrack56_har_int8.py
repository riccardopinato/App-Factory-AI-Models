#!/usr/bin/env python3
"""Real original UCI HAR subject-disjoint TinyML INT8 CPU model evaluation.

TAI-020 anomaly autoencoder on only WALKING train clips, 5 other activities as
anomalies; TAI-023 6-class daily ACTIVITY not a generic gesture detector.
Does not auto-certify E3 without source hashing, downstream catalog review.
"""
import argparse,hashlib,io,json,urllib.request,zipfile
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score,accuracy_score,confusion_matrix,precision_score,recall_score
URL="https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
SOURCE_SHA256="c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
ACTIVITY=["WALKING","WALKING_UPSTAIRS","WALKING_DOWNSTAIRS","SITTING","STANDING","LAYING"]

def download():
 with urllib.request.urlopen(urllib.request.Request(URL,headers={"User-Agent":"AppFactory-FastTrack56/1.0"}),timeout=120) as response:
  blob=response.read(110_000_001)
 if not blob or len(blob)>110_000_000:raise ValueError("official HAR source exceeds safety threshold")
 digest=hashlib.sha256(blob).hexdigest()
 if digest!=SOURCE_SHA256:raise ValueError("UCI original HAR publisher source checksum drift")
 return blob,digest

def extract():
 blob,source_sha=download()
 with zipfile.ZipFile(io.BytesIO(blob)) as outer:
  names=outer.namelist()
  if any(n.startswith("/") or ".." in Path(n).parts for n in names):raise ValueError("unsafe HAR archive")
  sub=next((x for x in names if x.lower().endswith("uci har dataset.zip")),None)
  if sub:
   inner=outer.read(sub)
   z=zipfile.ZipFile(io.BytesIO(inner))
  else:z=outer
  names=z.namelist()
  def read(split,stem):
   name=next((n for n in names if n.endswith(f"/{split}/{stem}_{split}.txt")),None)
   if not name:raise ValueError("missing UCI HAR official feature file "+stem)
   return z.read(name)
  def parse(split):
   arr=np.loadtxt(io.BytesIO(read(split,"X")),dtype=np.float32)
   labels=np.loadtxt(io.BytesIO(read(split,"y")),dtype=int)-1
   subjects=np.loadtxt(io.BytesIO(read(split,"subject")),dtype=int)
   return arr,labels,subjects
  train=parse("train");test=parse("test")
 if train[0].shape!=(7352,561) or test[0].shape!=(2947,561):
  raise ValueError(f"source HAR unexpected shape {train[0].shape} {test[0].shape}")
 if set(train[2])&set(test[2]):raise ValueError("data leakage: subjects overlap")
 return train,test,{"source":URL,"original_archive_sha256":source_sha,"source_bytes":len(blob),
 "train_subjects":len(set(train[2])),"test_subjects":len(set(test[2]))}

def calibrate_input(x,detail):
 scale,zero=detail["quantization"]
 if scale<=0:raise ValueError("model not truly input quantized")
 return np.clip(np.round(x/scale+zero),-128,127).astype(np.int8)

def collect(tflite,x):
 import tensorflow as tf
 interpreter=tf.lite.Interpreter(model_content=tflite,num_threads=2)
 interpreter.allocate_tensors()
 input_detail=interpreter.get_input_details()[0]
 out_detail=interpreter.get_output_details()[0]
 if input_detail["dtype"]!=np.int8 or out_detail["dtype"]!=np.int8:
  raise ValueError("not a fully-int8 source CPU graph")
 results=[]
 for sample in x:
  inp=calibrate_input(sample[None,:],input_detail)
  interpreter.set_tensor(input_detail["index"],inp);interpreter.invoke()
  output=interpreter.get_tensor(out_detail["index"])
  scale,zero=out_detail["quantization"]
  results.append((output.astype(np.float32)-zero)*scale)
 return np.concatenate(results,axis=0)

def main(task):
 import tensorflow as tf
 tf.keras.utils.set_random_seed(42);tf.config.threading.set_intra_op_parallelism_threads(2)
 (tr,train_labels,train_subjects),(te,test_labels,test_subjects),source=extract()
 out=Path("build/fasttrack56")/task;out.mkdir(parents=True,exist_ok=True)
 if task=="TAI-023":
  scaler=StandardScaler().fit(tr)
  xtr=np.clip(scaler.transform(tr),-7,7).astype(np.float32)
  xte=np.clip(scaler.transform(te),-7,7).astype(np.float32)
  model=tf.keras.Sequential([tf.keras.layers.Input((561,)),tf.keras.layers.Dense(36,activation="relu"),
        tf.keras.layers.Dense(24,activation="relu"),tf.keras.layers.Dense(6,activation="softmax")])
  model.compile(optimizer=tf.keras.optimizers.Adam(.003),loss="sparse_categorical_crossentropy",metrics=["accuracy"])
  model.fit(xtr,train_labels,batch_size=128,epochs=12,verbose=0,validation_split=.1,shuffle=True)
  def rep():
   for row in xtr[::30]:yield [row[None,:]]
  converter=tf.lite.TFLiteConverter.from_keras_model(model)
  converter.optimizations=[tf.lite.Optimize.DEFAULT]
  converter.representative_dataset=rep
  converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
  converter.inference_input_type=tf.int8;converter.inference_output_type=tf.int8
  data=converter.convert()
  pred=np.argmax(collect(data,xte),axis=1)
  report_metrics={"accuracy":round(float(accuracy_score(test_labels,pred)),6),
        "macro_f1":round(float(f1_score(test_labels,pred,average="macro")),6),
        "per_class_recall":{ACTIVITY[i]:round(float(recall_score(test_labels==i,pred==i)),6) for i in range(6)},
        "confusion_matrix":confusion_matrix(test_labels,pred).tolist()}
  quality=report_metrics["accuracy"]>=.86 and report_metrics["macro_f1"]>=.85
  task_scope="UCI HAR six daily activities, OFFICIAL subject-disjoint 30-person 50Hz original 561 feature vectors"
 else:
  # Training and threshold choice are restricted to official UCI TRAIN
  # subjects; the original nine TEST subjects are only evaluated once.
  # Stratification is by subject, never by row, to prevent subject leakage.
  source_subjects=sorted(set(train_subjects))
  rng=np.random.default_rng(42)
  rng.shuffle(source_subjects)
  val_subjects=set(source_subjects[:max(3,int(len(source_subjects)*.25))])
  fit_mask=np.array([s not in val_subjects for s in train_subjects])
  calibration_mask=~fit_mask
  if set(train_subjects[fit_mask])&set(train_subjects[calibration_mask]):
   raise ValueError("train/threshold validation subjects overlap")
  normal_fit=fit_mask&(train_labels==0)
  scaler=StandardScaler().fit(tr[normal_fit])
  train_x=np.clip(scaler.transform(tr[normal_fit]),-7,7).astype(np.float32)
  calibration_x=np.clip(scaler.transform(tr[calibration_mask]),-7,7).astype(np.float32)
  calibration_labels=(train_labels[calibration_mask]!=0)
  xte=np.clip(scaler.transform(te),-7,7).astype(np.float32)
  if min(sum(calibration_labels),sum(~calibration_labels))<25:
   raise ValueError("insufficient calibration positives/negatives")
  model=tf.keras.Sequential([tf.keras.layers.Input((561,)),tf.keras.layers.Dense(48,activation="relu"),
        tf.keras.layers.Dense(12,activation="relu"),tf.keras.layers.Dense(48,activation="relu"),
        tf.keras.layers.Dense(561,activation="linear")])
  model.compile(optimizer=tf.keras.optimizers.Adam(.0015),loss="mse")
  model.fit(train_x,train_x,epochs=26,batch_size=64,verbose=0,validation_split=.1,shuffle=True)
  def rep():
   for row in train_x[::10]:yield [row[None,:]]
  converter=tf.lite.TFLiteConverter.from_keras_model(model)
  converter.optimizations=[tf.lite.Optimize.DEFAULT];converter.representative_dataset=rep
  converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
  converter.inference_input_type=tf.int8;converter.inference_output_type=tf.int8
  data=converter.convert()
  calibrated=collect(data,calibration_x)
  calibration_error=np.mean((calibrated-calibration_x)**2,axis=1)
  # Threshold selection sees TRAIN-split validation labels ONLY, NEVER UCI TEST.
  # Predeclared operating region: subject-disjoint calibration FAR <= 0.18.
  # Only then maximize F1, with deterministic tie-break towards fewer alarms.
  candidates=np.unique(np.quantile(calibration_error[~calibration_labels],np.linspace(.80,.995,80)))
  eligible=[]
  for t in candidates:
   guess=calibration_error>t
   far=float(np.mean(guess[~calibration_labels]))
   if far<=.18:
    eligible.append((float(f1_score(calibration_labels,guess)), -far, float(t)))
  if not eligible: raise ValueError("no calibratable threshold at normal FAR <= 0.18")
  _,_,threshold=max(eligible)
  chosen_guess=calibration_error>threshold
  reconstructed=collect(data,xte)
  anomaly=np.mean((reconstructed-xte)**2,axis=1)>threshold
  ground=test_labels!=0
  report_metrics={"normal_class":"WALKING","anomaly_definition":"ALL_FIVE_OTHER_ACTIVITY_CLASSES",
   "threshold_policy":"subject-disjoint TRAIN subjects, calibration FAR<=0.18, max F1; UCI TEST untouched",
   "threshold":round(threshold,6),
   "calibration_subjects":len(val_subjects),
   "model_training_subjects":len(set(train_subjects[fit_mask])),
   "calibration_normal":int(sum(~calibration_labels)),
   "calibration_anomaly":int(sum(calibration_labels)),
   "calibration_f1":round(float(f1_score(calibration_labels,chosen_guess)),6),
   "calibration_normal_false_alarm_rate":round(float(np.mean(chosen_guess[~calibration_labels])),6),
   "binary_f1":round(float(f1_score(ground,anomaly)),6),
   "anomaly_precision":round(float(precision_score(ground,anomaly)),6),
   "anomaly_recall":round(float(recall_score(ground,anomaly)),6),
   "normal_false_alarm_rate":round(float(np.mean(anomaly[~ground])),6),
   "test_normal":int(sum(~ground)),"test_anomaly":int(sum(ground))}
  quality=report_metrics["binary_f1"]>=.85 and report_metrics["anomaly_recall"]>=.85 and report_metrics["normal_false_alarm_rate"]<=.20
  task_scope="UCI HAR walking-only trained INT8 anomaly reconstruction with subject-disjoint train calibration and untouched test subjects"

 file=out/"model_int8.tflite";file.write_bytes(data)
 preprocess={"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),
            "feature_count":561,"task":task,"labels":ACTIVITY if task=="TAI-023" else ["WALKING","OTHER_ACTIVITY"],
            "quality_threshold":report_metrics.get("threshold"),"source":source["original_archive_sha256"]}
 setup=json.dumps(preprocess,sort_keys=True,separators=(",",":")).encode()
 (out/"preprocess.json").write_bytes(setup)
 total=len(data)+len(setup)
 report={"model_id":task,"source_assets":source,"genuine_subject_disjoint_holdout":True,
   "train_rows":7352,"test_rows":2947,"source_train_and_test_subjects_disjoint":True,
   "full_pack_bytes":total,"model_sha256":hashlib.sha256(data).hexdigest(),
   "preprocess_sha256":hashlib.sha256(setup).hexdigest(),"metrics":report_metrics,
   "quality_gate_pass":bool(quality and total<10_000_000),
   "int8_CPU_inference_verified":True,"model_file_included_in_evidence":True,
   "E3_promoted":False,"limits":"No actual Android sensor feeds, no gesture recognition / fall detection; only 6 UCI HAR activities with precomputed 561 offline features"}
 (out/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"model":task,"pack":total,"model_sha":report["model_sha256"],
   "metrics":report_metrics,"gate":report["quality_gate_pass"]},sort_keys=True))

if __name__=="__main__":
 parser=argparse.ArgumentParser();parser.add_argument("--model",required=True,choices=["TAI-020","TAI-023"])
 main(parser.parse_args().model)

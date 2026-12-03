#!/usr/bin/env python3
"""FastTrack 5.6 independent original UCI tabular model training + real holdouts.

An E3 is never assigned by this runner. Models serialized to disk, source bytes
SHA-pinned in reports, multiple independent stratified holdout splits. The donor
is explicitly task-specific, never Battery Guard device evidence.
"""
import argparse, csv, hashlib, io, json, zipfile, urllib.request
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score,roc_auc_score,accuracy_score,precision_score,recall_score
from xgboost import XGBClassifier

SOURCES={
 "banknote":"https://archive.ics.uci.edu/static/public/267/banknote+authentication.zip",
 "wine":"https://archive.ics.uci.edu/static/public/186/wine+quality.zip",
}
SOURCE_SHA256={"banknote":"1e2acd9a2085fadf3d8145c12d3d22af853320d52294a6590c2eaf75fdc05227",
 "wine":"3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4"}

def download(label):
 url=SOURCES[label]
 with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"AppFactory-FastTrack56/1.0"}),timeout=90) as r:
  data=r.read(3_000_001)
 if not data or len(data)>3_000_000:raise ValueError("publisher dataset absent or exceeds cap")
 digest=hashlib.sha256(data).hexdigest()
 if digest!=SOURCE_SHA256[label]:raise ValueError("official publisher dataset source SHA changed")
 return data,digest

def members(data):
 z=zipfile.ZipFile(io.BytesIO(data))
 names=z.namelist()
 for n in names:
  if n.startswith("/") or ".." in Path(n).parts:raise ValueError("unsafe original source archive")
 return z,names

def source_data(task):
 if task=="TAI-012":
  raw,digest=download("banknote");z,names=members(raw)
  name=next((x for x in names if x.lower().endswith("data_banknote_authentication.txt")),None)
  if not name:raise ValueError("official banknote dataset file missing")
  lines=z.read(name).decode().splitlines()
  arr=np.array([list(map(float,row)) for row in csv.reader(lines) if row],dtype=np.float64)
  if arr.shape!=(1372,5):raise ValueError("original UCI banknote dimensions changed")
  x,y=arr[:,:4],arr[:,4].astype(int)
  return x,y,[{"url":SOURCES["banknote"],"sha256":digest,"archive_bytes":len(raw)}],"UCI-267 banknote wavelet authentic/counterfeit"
 if task=="TAI-018":
  raw,digest=download("wine");z,names=members(raw)
  chunks=[];assets=[]
  for file,label,size in (("winequality-red.csv",0,1599),("winequality-white.csv",1,4898)):
   name=next((n for n in names if n.lower().endswith(file)),None)
   if not name:raise ValueError("publisher wine file missing "+file)
   source=z.read(name)
   rows=list(csv.reader(source.decode("utf-8-sig").splitlines(),delimiter=";"))
   x=np.array([list(map(float,r)) for r in rows[1:] if r],dtype=np.float64)
   if x.shape!=(size,12):raise ValueError("publisher wine dimensions changed")
   chunks.append((x[:,:11],np.full(len(x),label,dtype=int)))
   assets.append({"filename":file,"sha256":hashlib.sha256(source).hexdigest(),"bytes":len(source)})
  return np.concatenate([c[0] for c in chunks]),np.concatenate([c[1] for c in chunks]),[{"url":SOURCES["wine"],"sha256":digest,"archive_bytes":len(raw),"files":assets}],"UCI-186 physicochemical red vs white wine classification"
 raise ValueError("unknown job")

def run(task):
 x,y,sources,domain=source_data(task)
 if not np.isfinite(x).all() or sorted(np.unique(y).tolist())!=[0,1]:raise ValueError("invalid real dataset")
 output=Path("build/fasttrack56")/task;output.mkdir(parents=True,exist_ok=True)
 cases=[]
 for seed in (17,29,43,59,71):
  a,b=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=seed)
  clf=XGBClassifier(n_estimators=70,max_depth=3,learning_rate=.13,subsample=.9,
      colsample_bytree=.95,objective="binary:logistic",n_jobs=1,random_state=seed,
      eval_metric="logloss",tree_method="hist")
  clf.fit(x[a],y[a])
  model=output/f"seed-{seed}.ubj";clf.save_model(str(model))
  payload=model.read_bytes()
  # Newly deserialized model must exactly reproduce original CPU probabilities
  check=XGBClassifier();check.load_model(str(model))
  scores=clf.predict_proba(x[b])[:,1];again=check.predict_proba(x[b])[:,1]
  if not np.allclose(scores,again,atol=1e-8):raise ValueError("serialized original learner mismatch")
  pred=(scores>=.5).astype(int)
  cases.append({"seed":seed,"train":len(a),"holdout":len(b),"model_bytes":len(payload),
   "model_sha256":hashlib.sha256(payload).hexdigest(),"f1":round(float(f1_score(y[b],pred)),6),
   "roc_auc":round(float(roc_auc_score(y[b],scores)),6),
   "precision":round(float(precision_score(y[b],pred)),6),
   "recall":round(float(recall_score(y[b],pred)),6),
   "accuracy":round(float(accuracy_score(y[b],pred)),6),
   "serialized_model_roundtrip_verified":True})
 best=cases[0]
 gate=min(c["f1"] for c in cases)>=.90 and min(c["roc_auc"] for c in cases)>=.95 and max(c["model_bytes"] for c in cases)<10_000_000
 report={"model_id":task,"source_assets":sources,"domain":domain,"feature_count":x.shape[1],
   "original_rows":len(y),"class_counts":np.bincount(y).tolist(),"five_independent_stratified_holdouts":cases,
   "selected_seed":best["seed"],"selected_model_bytes":best["model_bytes"],
   "selected_model_sha256":best["model_sha256"],"original_xgboost_cpu_inference":True,
   "quality_gate_pass":gate,"evidence_level_unchanged":"E0",
   "not_battery_guard_device_data":True,"not_independent_external_corpus":True,
   "rights_and_android_not_certified":True}
 (output/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"model":task,"gate":gate,"scope":domain,"selected_sha":best["model_sha256"],
 "selected_bytes":best["model_bytes"],"f1":[c["f1"] for c in cases],"auc":[c["roc_auc"] for c in cases]},sort_keys=True))

if __name__=="__main__":
 parser=argparse.ArgumentParser();parser.add_argument("--model",required=True,choices=["TAI-012","TAI-018"])
 run(parser.parse_args().model)

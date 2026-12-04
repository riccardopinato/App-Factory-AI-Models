#!/usr/bin/env python3
"""TAI-019 publisher-source LightGBM *trained* model, not an untrained framework.

Original UCI Wine Quality CSV train/holdout, five independent stratified splits,
LightGBM binary red vs white classification. Each split saves and reloads a
booster and performs CPU inference; logs actual model hashes/bytes and metrics.
A successful experiment does not automatically grant E3.
"""
import csv,hashlib,io,json,urllib.request,zipfile
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score,roc_auc_score,accuracy_score
import lightgbm as lgb

SOURCE="https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
SOURCE_SHA="3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4"
SEEDS=(17,29,43,59,71)

def main():
 with urllib.request.urlopen(urllib.request.Request(SOURCE,headers={"User-Agent":"AppFactory-FastTrack58/1.0"}),timeout=90) as r:
  data=r.read(3_000_001)
 if not data or len(data)>3_000_000:raise ValueError("publisher download bounds")
 sha=hashlib.sha256(data).hexdigest()
 if sha!=SOURCE_SHA:raise ValueError("official publisher source SHA drift")
 X=[];y=[];src=[]
 with zipfile.ZipFile(io.BytesIO(data)) as archive:
  for name,label,count in (("winequality-red.csv",0,1599),("winequality-white.csv",1,4898)):
   member=next((x for x in archive.namelist() if x.endswith(name)),None)
   if member is None:raise ValueError("official CSV missing "+name)
   raw=archive.read(member);rows=list(csv.reader(raw.decode("utf-8-sig").splitlines(),delimiter=";"))
   samples=np.array([list(map(float,row)) for row in rows[1:] if row],dtype=np.float64)
   if samples.shape!=(count,12) or not np.isfinite(samples).all():raise ValueError("official CSV dimensions invalid")
   X.extend(samples[:,:11]);y.extend([label]*len(samples))
   src.append({"name":name,"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)})
 X=np.array(X,dtype=np.float32);y=np.array(y,dtype=np.int32)
 out=Path("build/fasttrack58/TAI-019");out.mkdir(parents=True,exist_ok=True)
 cases=[]
 for seed in SEEDS:
  train,test=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=seed)
  clf=lgb.LGBMClassifier(n_estimators=70,max_depth=4,num_leaves=12,learning_rate=.13,
    max_bin=127,n_jobs=1,verbosity=-1,random_state=seed,deterministic=True,force_col_wise=True)
  clf.fit(X[train],y[train])
  file=out/f"seed-{seed}.txt";clf.booster_.save_model(str(file))
  raw=file.read_bytes()
  reloaded=lgb.Booster(model_file=str(file))
  scores=clf.predict_proba(X[test])[:,1]
  recovered=reloaded.predict(X[test])
  if not np.allclose(scores,recovered,atol=1e-8,rtol=1e-8):raise ValueError("serialized LightGBM inference disagreement")
  predicted=(recovered>=.5).astype(int)
  cases.append({"seed":seed,"train":len(train),"holdout":len(test),
    "checkpoint_bytes":len(raw),"checkpoint_sha256":hashlib.sha256(raw).hexdigest(),
    "original_model_reloaded":True,
    "f1":round(float(f1_score(y[test],predicted)),6),
    "roc_auc":round(float(roc_auc_score(y[test],recovered)),6),
    "accuracy":round(float(accuracy_score(y[test],predicted)),6)})
 quality=min(x["f1"] for x in cases)>=.90 and min(x["roc_auc"] for x in cases)>=.95
 small=max(x["checkpoint_bytes"] for x in cases)<10000000
 report={"model_id":"TAI-019","source_url":SOURCE,"source_archive_sha256":sha,
  "source_archive_bytes":len(data),"original_publisher_csv":src,
  "original_samples":len(y),"input_features":11,"classes":["red","white"],
  "five_independent_stratified_holdouts":cases,
  "selected_checkpoint_bytes":cases[0]["checkpoint_bytes"],
  "selected_checkpoint_sha256":cases[0]["checkpoint_sha256"],
  "real_cpu_inference_after_disk_reload":True,
  "technical_E3_candidate":bool(small and quality),
  "model_license_reviewed_for_distribution":False,"android_runtime_tested":False,
  "task_scope":"red-vs-white classification from UCI wine lab physicochemical features, NOT Battery Guard or TrailPath"}
 (out/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"model":"TAI-019","quality":quality,"small":small,
   "checkpoint_bytes":cases[0]["checkpoint_bytes"],"checkpoint_sha256":cases[0]["checkpoint_sha256"],
   "f1":[x["f1"] for x in cases],"auc":[x["roc_auc"] for x in cases]},sort_keys=True))

if __name__=="__main__":main()

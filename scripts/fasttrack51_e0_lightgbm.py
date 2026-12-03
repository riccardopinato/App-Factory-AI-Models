#!/usr/bin/env python3
"""Actual TAI-019 LightGBM source-pinned industrial data experiment, E0 no promotion."""
import hashlib,io,json
from pathlib import Path
from scripts.fasttrack50_real_campaigns import SENSOR_URL,SENSOR_SHA,SENSOR_REV,fetch
from scripts.validate_registry import MAX_BYTES

def run():
 import pandas as pd,numpy as np,lightgbm as lgb
 from sklearn.model_selection import train_test_split
 from sklearn.metrics import roc_auc_score,average_precision_score,f1_score,precision_score,recall_score
 raw=fetch(SENSOR_URL,2_000_000)
 if hashlib.sha256(raw).hexdigest()!=SENSOR_SHA: raise ValueError("pinned upstream data drift")
 df=pd.read_csv(io.BytesIO(raw))
 cols=["Air temperature [K]","Process temperature [K]","Rotational speed [rpm]","Torque [Nm]","Tool wear [min]"]
 if len(df)!=10000 or not set(cols+["Type","Machine failure"])<=set(df): raise ValueError("source schema drift")
 X=df[cols].astype("float32").copy()
 X.columns=["air_temp_K","process_temp_K","rpm","torque_Nm","tool_wear_min"]
 for typ in ("L","M","H"): X["type_"+typ]=(df["Type"]==typ).astype("float32")
 y=df["Machine failure"].astype(int)
 out=Path("build/fasttrack51-lightgbm");out.mkdir(parents=True,exist_ok=True)
 rows=[]
 for seed in (17,29,49,71,103):
  xtr,xte,ytr,yte=train_test_split(X,y,test_size=.20,random_state=seed,stratify=y)
  m=lgb.LGBMClassifier(n_estimators=90,max_depth=3,num_leaves=7,learning_rate=.08,class_weight="balanced",random_state=seed,n_jobs=2,verbose=-1)
  m.fit(xtr,ytr)
  prob=m.predict_proba(xte)[:,1];pred=prob>=.5
  pack=m.booster_.model_to_string().encode()
  if not 0<len(pack)<MAX_BYTES: raise ValueError("model overweight")
  record={"seed":seed,"train":len(ytr),"test":len(yte),"positive_test":int(yte.sum()),"checkpoint_bytes":len(pack),"sha256":hashlib.sha256(pack).hexdigest(),"roc_auc":round(float(roc_auc_score(yte,prob)),6),"average_precision":round(float(average_precision_score(yte,prob)),6),"precision":round(float(precision_score(yte,pred,zero_division=0)),6),"recall":round(float(recall_score(yte,pred,zero_division=0)),6),"f1":round(float(f1_score(yte,pred,zero_division=0)),6)}
  if seed==49:
   (out/"lightgbm-seed49.txt").write_bytes(pack)
   restored=lgb.Booster(model_str=pack.decode())
   if not np.allclose(restored.predict(xte),prob,atol=1e-6):raise ValueError("serialized runtime drift")
   record["serialization_checked"]=True
  rows.append(record)
 report={"model_id":"TAI-019","source_sha256":SENSOR_SHA,"source_revision":SENSOR_REV,"source_is_synthetic_industrial":True,"phone_sensor_evidence":False,"features":list(X.columns),"trials":rows,"evidence_level_unchanged":"E0","android_tested":False,"runtime_pack_verified":False}
 (out/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"model":"TAI-019","trials":rows,"promotion":False},sort_keys=True),flush=True)
if __name__=="__main__":run()

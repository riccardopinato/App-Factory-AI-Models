#!/usr/bin/env python3
"""Real original-source UCI SMS Spam corpus fastText training; E0 until all E3 gates.
Original download SHA recorded in UCI dataset mirror metadata, fail closed on drift.
"""
import hashlib,io,json,tempfile,urllib.request,zipfile
from pathlib import Path
SOURCE_URL="https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
SOURCE_SHA="1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"

def run():
 import fasttext
 from sklearn.model_selection import train_test_split
 from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
 with urllib.request.urlopen(urllib.request.Request(SOURCE_URL,headers={"User-Agent":"AppFactory-FastTrack51/1.0"}),timeout=60) as response:
  if response.geturl()!=SOURCE_URL:raise ValueError("unexpected UCI dataset redirect")
  raw=response.read(500000)
 if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:raise ValueError("original UCI data SHA mismatch")
 with zipfile.ZipFile(io.BytesIO(raw)) as archive:
  files=[x for x in archive.namelist() if x.split("/")[-1]=="SMSSpamCollection"]
  if len(files)!=1:raise ValueError("UCI original SMS file missing")
  data=archive.read(files[0])
 rows={}
 for line in data.decode("utf-8",errors="replace").splitlines():
  label,sep,msg=line.partition("\t")
  if not sep or label not in ("spam","ham"):raise ValueError("UCI label row invalid")
  normalized=" ".join(msg.split())
  if not normalized:continue
  if normalized in rows and rows[normalized]!=label:raise ValueError("duplicate with conflicting labels")
  rows[normalized]=label
 pairs=sorted((f"__label__{label}",msg) for msg,label in rows.items())
 if not 4500<=len(pairs)<=5574:raise ValueError("UCI dataset unexpected sample count")
 result=[];out=Path("build/fasttrack51-spam");out.mkdir(parents=True,exist_ok=True)
 for seed in (17,49,71):
  train,test=train_test_split(pairs,test_size=.20,random_state=seed,stratify=[x[0] for x in pairs])
  with tempfile.TemporaryDirectory() as work:
   training=Path(work)/"training.txt"
   training.write_text("\n".join(f"{lab} {msg}" for lab,msg in train)+"\n",encoding="utf-8")
   model=fasttext.train_supervised(input=str(training),lr=.5,epoch=20,wordNgrams=2,dim=24,minCount=1,thread=1,verbose=0)
   model.quantize(input=str(training),qnorm=True,retrain=True,cutoff=30000,dsub=2,verbose=0)
   artifact=Path(work)/"model.ftz";model.save_model(str(artifact));pack=artifact.read_bytes()
   if not 0<len(pack)<10000000:raise ValueError("model above limit")
   expected=[lab for lab,_ in test];actual=[model.predict(msg)[0][0] for _,msg in test]
   info={"seed":seed,"train":len(train),"holdout":len(test),"checkpoint_bytes":len(pack),"checkpoint_sha256":hashlib.sha256(pack).hexdigest(),"accuracy":round(float(accuracy_score(expected,actual)),6),"spam_precision":round(float(precision_score(expected,actual,pos_label="__label__spam")),6),"spam_recall":round(float(recall_score(expected,actual,pos_label="__label__spam")),6),"spam_f1":round(float(f1_score(expected,actual,pos_label="__label__spam")),6),"confusion_matrix_ham_spam":confusion_matrix(expected,actual,labels=["__label__ham","__label__spam"]).tolist()}
   if seed==49:
    (out/"sms-spam-seed49.ftz").write_bytes(pack)
    reloaded=fasttext.load_model(str(out/"sms-spam-seed49.ftz"))
    if any(reloaded.predict(msg)[0][0]!=actual[i] for i,(_,msg) in enumerate(test)):raise ValueError("checkpoint failed reload")
    info["serialized_reload_verified"]=True
   result.append(info)
 report={"experiment":"FASTTRACK51_E0_SMS_SPAM_REAL_TRAINING","model_id":"TAI-026","dataset_sha256":SOURCE_SHA,"dataset_url":SOURCE_URL,"deduplicated_rows":len(pairs),"trials":result,"dataset_language":"English","android_tested":False,"consumer_approved":False,"stage_unchanged":"E0","limits":"English SMS corpus, correlated train/test splits, no Italian email spam or mobile quality verification; custom checkpoint not original publisher pretrained"}
 (out/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"model":"TAI-026","trials":result,"promotion":False},sort_keys=True),flush=True)
if __name__=="__main__":run()

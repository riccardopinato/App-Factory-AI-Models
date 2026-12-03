#!/usr/bin/env python3
"""FastTrack 5.2 TAI-019 E3 candidate: execute original training and fail-closed quality gate.
This does not change grade: independent domain corpus and permanent model provenance
remain separate evidence requirements, even when internal holdout scores pass.
"""
import hashlib,json
from pathlib import Path
from scripts.fasttrack51_e0_lightgbm import run as source_run
MODEL="TAI-019"
ROOT=Path("build/fasttrack51-lightgbm")
CHECKPOINT="lightgbm-seed49.txt"
THRESHOLDS={"f1":0.65,"precision":0.55,"recall":0.6,"average_precision":0.6}
SEEDS=5
EXPECTED_TRAIN=8000
EXPECTED_TEST=2000

def validate(report,pack):
 trials=report["trials"]
 if len(trials)!=SEEDS or len(set(t["seed"] for t in trials))!=SEEDS:
  raise AssertionError("independent seeded trial cardinality missing")
 selected=next(t for t in trials if t["seed"]==49)
 if not (0<len(pack)<10000000):
  raise AssertionError("model checkpoint size invalid")
 sha=hashlib.sha256(pack).hexdigest()
 key="sha256" if MODEL=="TAI-019" else "checkpoint_sha256"
 if sha!=selected[key]:
  raise AssertionError("measured SHA differs from serialized model")
 for t in trials:
  train=t.get("train",t.get("train_rows"))
  test=t.get("test",t.get("holdout",t.get("holdout_rows")))
  if train!=EXPECTED_TRAIN or test!=EXPECTED_TEST:
   raise AssertionError("unexpected heldout split: potential leakage/source drift")
  for name in THRESHOLDS:
   if name not in t: raise AssertionError("metric missing: "+name)
  if t.get("checkpoint_bytes",0)>=10000000:raise AssertionError("oversized trained model")
 quality={key:all(t[key]>=minimum for t in trials) for key,minimum in THRESHOLDS.items()}
 metrics={key:[round(t[key],6) for t in trials] for key in THRESHOLDS}
 return {"model_id":MODEL,"source_training_verified":True,
   "checkpoint_sha256":sha,"checkpoint_bytes":len(pack),"source_trials":SEEDS,
   "holdout_rows_per_trial":EXPECTED_TEST,"train_rows_per_trial":EXPECTED_TRAIN,
   "thresholds":THRESHOLDS,"quality_gates":quality,"all_quality_gates_pass":all(quality.values()),
   "observed_metrics":metrics,
   "external_independent_corpus_verified":False,
   "durable_immutable_checkpoint_url_verified":False,
   "all_runtime_dependencies_packaged":False,
   "android_device_tested":False,"commercial_release_approved":False,
   "automated_E3_promotion":False,
   "conclusion":"E3_BLOCKED_PROVENANCE_OR_INDEPENDENT_QUALITY" if all(quality.values()) else "E3_BLOCKED_QUALITY_AND_PROVENANCE"}

def main():
 source_run()
 report=json.loads((ROOT/"report.json").read_text())
 result=validate(report,(ROOT/CHECKPOINT).read_bytes())
 out=ROOT/"e3-gate.json"
 out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"model":MODEL,"quality":result["quality_gates"],
  "checkpoint_bytes":result["checkpoint_bytes"],"stage_promotion":False,
  "conclusion":result["conclusion"]},sort_keys=True),flush=True)

if __name__=="__main__":main()

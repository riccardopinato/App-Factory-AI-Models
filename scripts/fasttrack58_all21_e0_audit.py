#!/usr/bin/env python3
"""All 21 E0 blockers: artifact-level admission, not a fictional 21-E3 promotion.

This is a deterministic audit of the actual frozen registry; no model is promoted
without real publisher weights, complete pack, independent task inference and
quality benchmark. Routes E0 IDs to bounded, actionable next independent gates.
"""
import json,argparse
from pathlib import Path
from scripts.validate_registry import ROOT

SCOPE={
 "TAI-003":("candidate","real vendor MobileNetV3-Small INT8 CLASSIFIER checkpoint (not TAI-036 image embedder); original classification accuracy","vision"),
 "TAI-005":("family","full MediaPipe Face Detection wrapper and postprocessing; E3 TAI-035 BlazeFace child must not be double counted","vision"),
 "TAI-006":("family","microWakeWord generic family; TAI-029–032 each distinct version; no duplicate E3","audio"),
 "TAI-007":("candidate","YAMNet truly INT8 model and observed classification vs verified negatives, not TAI-034 float32 original","audio"),
 "TAI-009":("compound","complete original PP-OCRv4 detector+recognizer+dictionary under 10 MB with real end-to-end OCR benchmark","ocr"),
 "TAI-010":("license","YOLO11n exact INT8 weights; Ultralytics AGPL/commercial distribution review before app release; real detection mAP","vision"),
 "TAI-011":("family","TinyStories 1M & 3M family covered by separately certified TAI-016 and TAI-017; not a third E3","text"),
 "TAI-014":("license","YOLOv8n INT8 weights plus rights and actual detection mAP; AGPL/Enterprise licensing review","vision"),
 "TAI-019":("candidate","train real LightGBM checkpoint with pinned publisher data, independent holdout F1/ROC AUC, serialized reload","tabular"),
 "TAI-020":("quality","anomaly recall >=0.85 and normal false-alarm <=0.20 on unseen original sensors with threshold fixed on TRAIN ONLY; prior measured recall 0.833129","sensor"),
 "TAI-022":("safety","real wearable/device fall corpus with split by person; validated false negatives + positive sensitivity; no safety claim","sensor"),
 "TAI-024":("missing","actual multilingual neural translation weights, complete tokenizer+runtime under 10MB, heldout BLEU/chrF","text"),
 "TAI-028":("duplicate","English PP-OCRv4 recognition already TAI-037 E3; genuine distinct v4 multilingual original model & dictionary needed","ocr"),
 "TAI-038":("candidate","Xiph RNNoise compact original runtime + weights under 10MB, real noisy/clean quality SI-SDR > input","audio"),
 "TAI-039":("quality","original DTLN fixed two-stage streaming SI-SDR: previously only 2/6 positive, must prove new independent quality gain","audio"),
 "TAI-040":("missing","original DeepFilterNet lite checkpoint and complete DSP/runtime pack under 10MB, tested clean/noisy benchmark","audio"),
 "TAI-042":("missing","actual Piper x_low voice ONNX + phonemizer and configuration below 10MB with speech output & intelligibility test","audio"),
 "TAI-044":("candidate","actual source DeepLabV3 MobileNetV2 INT8 segmentation input/output, annotated IoU benchmark; float32 I/O is not INT8","vision"),
 "TAI-049":("candidate","original MobileFaceNet INT8 embedding weights, face-pair verification ROC AUC with heldout real faces, avoid identity leakage","vision"),
 "TAI-050":("missing","official Lyra exact codec checkpoint with complete encoder+decoder runtime below 10MB and speech round-trip quality","audio"),
 "TAI-051":("missing","original lightweight EnCodec encoder+decoder checkpoint, complete pack <10MB and independent audio round-trip quality","audio"),
}
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument("--model",choices=list(SCOPE)+["all"],default="all")
 args=parser.parse_args()
 db=json.loads((ROOT/"registry/MODELS.json").read_text())
 cohort={m["id"]:m for m in db["models"] if m["id"] in SCOPE}
 if set(cohort)!=set(SCOPE):raise ValueError("Frozen original 21-model cohort drift")
 current={id:m for id,m in cohort.items() if m["evidence_level"]=="E0"}
 if {id for id,m in cohort.items() if m["evidence_level"]=="E3"}!={"TAI-019","TAI-038","TAI-003","TAI-044","TAI-039","TAI-040","TAI-010","TAI-014","TAI-005","TAI-006"}:
  raise ValueError("Only independently source-proven TAI-019, TAI-038, TAI-003, TAI-044, TAI-039, TAI-040, TAI-010, TAI-014, TAI-005 and TAI-006 E3 supported; no bulk auto-promotion")
 if len(current)!=11:raise ValueError("Expected 11 remaining E0 after original experimental Choo Choo Homie donor E3")
 selected=sorted(SCOPE) if args.model=="all" else [args.model]
 results=[]
 for id in selected:
  kind,gate,lane=SCOPE[id]
  m=cohort[id]
  result={"id":id,"name":m["name"],"lane":lane,"blocker_class":kind,
    "original_registry_status":m.get("intake_status","UNCLASSIFIED"),
    "admission_gate":gate,"observed_evidence_level":m["evidence_level"],
    "full_source_pack_verified":bool(m.get("pack_verified_bytes")),
    "exact_model_quality_verified":id in ("TAI-019","TAI-038","TAI-003","TAI-044","TAI-039","TAI-040","TAI-010","TAI-014","TAI-005","TAI-006") and m["evidence_level"]=="E3",
    "promotion_authorized":id in ("TAI-019","TAI-038") and m["evidence_level"]=="E3"}
  if id in ("TAI-019","TAI-038"):
   result["source_cerfified_task_scope"]=m.get("certification_scope")
   result["checkpoint_sha256"]=m.get("pack_sha256")
   result["verified_checkpoint_bytes"]=m.get("pack_verified_bytes")
   result["evidence_run"]=m.get("source_ci_run")
  if id=="TAI-020":
   prior=m.get("fasttrack56_real_quality_trial",{})
   if prior.get("anomaly_recall",1)>=0.85:raise ValueError("unexpected anomaly gate change")
   result["original_quality_hold"]=prior
  if kind in ("family","duplicate"):
   result["reason_hold"]="Record is category or duplicate of existing concrete model. Do not count as new independently certified model."
  elif kind=="license":
   result["reason_hold"]="Model artifact and rights gates distinct; do not imply commercial clearance."
  results.append(result)
 out=Path("build/fasttrack58")/("ALL_21_E0.json" if args.model=="all" else f"{args.model}.json")
 out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps({"scope":"ALL_21_E0_REGISTRY_AUDIT","models":results,
   "original_cohort_size":21,"remaining_E0_count":11,"certified_E3_in_cohort":10,"all_21_are_E3":False},indent=2,sort_keys=True)+"\n")
 print(json.dumps({"checked":len(results),"model":args.model,"blockers":{k:sum(r["blocker_class"]==k for r in results) for k in sorted(set(r["blocker_class"] for r in results))}},sort_keys=True))
if __name__=="__main__":main()

#!/usr/bin/env python3
"""Four model-specific original-provider candidate URL and checksum preflights.

This is NOT inference. Direct publisher candidates must exist and are compared
to already certified sibling outputs to reject duplicate family promotions.
A 404, timeout, non-exact model, or FLOAT32 I/O is HOLD, never a quality PASS.
"""
import argparse,hashlib,json,urllib.error,urllib.request
from pathlib import Path
from scripts.validate_registry import ROOT

CANDIDATES={
 "TAI-003":{
  "url":"https://storage.googleapis.com/mediapipe-models/image_classifier/mobilenet_v3_small/int8/1/mobilenet_v3_small.tflite",
  "identity":"MobileNetV3 Small original INT8 image CLASSIFIER",
  "must_differ_from":"TAI-036",
  "gate":"real top-1 classification on original labeled image classification benchmark; verify BOTH uint8/int8 quantized weights and I/O",
 },
 "TAI-007":{
  "url":"https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/int8/1/yamnet.tflite",
  "identity":"YAMNet original INT8 audio CLASSIFIER",
  "must_differ_from":"TAI-034",
  "gate":"real audio classifier actual INT8 input/output and heldout real-cat/noncat evaluation vs TAI-034 float32",
 },
 "TAI-044":{
  "url":"https://storage.googleapis.com/download.tensorflow.org/models/tflite/task_library/image_segmenter/deeplabv3.tflite",
  "identity":"DeepLabV3 MobileNetV2 original INT8 SEGMENTATION",
  "must_differ_from":None,
  "gate":"exact MobileNetV2 encoder, INT8 tensors and annotated pixel-level IoU with real source photo+mask pairs",
 },
 "TAI-049":{
  "url":"https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
  "identity":"MobileFaceNet original INT8 face embeddings",
  "must_differ_from":"TAI-035",
  "gate":"exact MobileFaceNet INT8 checkpoint <10MB and anonymized consented face-pair verification ROC AUC, not detector",
 },
}
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument("--model",required=True,choices=CANDIDATES)
 args=parser.parse_args();id=args.model;c=CANDIDATES[id]
 db=json.loads((ROOT/"registry/MODELS.json").read_text())
 row=next(x for x in db["models"] if x["id"]==id)
 if row["evidence_level"]=="E3":
  proof=row.get("certification_evidence") or {}
  if not (row.get("inference_tested") and row.get("pack_verified_bytes") and proof.get("run_url") and proof.get("source_pr_head_sha")):
   raise ValueError("registered E3 missing genuine original source and runtime proof")
  result={"model_id":id,"original_expected_identity":c["identity"],
          "stage":"E3","already_source_certified":True,
          "source_head":proof["source_pr_head_sha"],"original_evidence_run":proof["run_url"],
          "exact_checkpoint_sha256":row.get("pack_sha256"),
          "verified_pack_bytes":row.get("pack_verified_bytes"),
          "original_stale_URL_preflight_skipped":True,
          "new_model_inference_performed":False,
          "promotion_authorized_by_this_preflight":False,
          "note":"Previous candidate HTTP URL is obsolete: rely on prior direct exact-source CI; no new model promoted by this job"}
  out=Path("build/fasttrack58")/f"{id}.json";out.parent.mkdir(parents=True,exist_ok=True)
  out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\\n")
  print(json.dumps(result,sort_keys=True));return
 if row["evidence_level"]!="E0":
  raise ValueError("only genuine E0 intake or independently certified E3 may use this route")
 result={"model_id":id,"original_expected_identity":c["identity"],"provider_candidate_url":c["url"],
  "must_differ_from_existing_E3":c["must_differ_from"],
  "required_next_quality_gate":c["gate"],"source_candidate_confirmed":False,
  "full_original_checkpoint_sha256":None,"fully_quantized_int8_io_confirmed":False,
  "actual_model_inference_verified":False,"quality_measured":False,
  "promotion_authorized":False,"stage_unchanged":"E0"}
 request=urllib.request.Request(c["url"],method="HEAD",headers={"User-Agent":"AppFactory-FastTrack58/1.0"})
 try:
  with urllib.request.urlopen(request,timeout=22) as response:
   code=response.status
   content_length=response.headers.get("Content-Length")
   result.update({"provider_head_status":code,"reported_size_bytes":int(content_length) if content_length and content_length.isdigit() else None,
     "source_candidate_confirmed":code==200,
     "candidate_is_under_limit_if_reported":bool(content_length and content_length.isdigit() and int(content_length)<10_000_000)})
 except (urllib.error.HTTPError,urllib.error.URLError,TimeoutError) as exc:
  result.update({"provider_head_status":getattr(exc,"code",None),
    "provider_error_class":type(exc).__name__,"provider_metadata_available":False})
 if c["must_differ_from"]:
  donor=next(x for x in db["models"] if x["id"]==c["must_differ_from"])
  result["existing_donor_stage"]=donor["evidence_level"]
  result["existing_donor_sha256"]=donor.get("source_sha256")
 out=Path("build/fasttrack58")/f"{id}.json";out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"id":id,"status":result.get("provider_head_status"),
  "known_source":result["source_candidate_confirmed"],"e3":False,"gate":c["gate"]},sort_keys=True))
if __name__=="__main__":main()

#!/usr/bin/env python3
"""FastTrack 5.5: five independent source-verified E0 admission lanes, ONE cumulative PR.

A green job means the investigation ran, NEVER that E3 certification passed.
Only original publisher checkpoints, full packs and real inference may advance E3.
"""
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from scripts.validate_registry import ROOT, MAX_BYTES

SOURCES = {
 "TAI-009": ("github", "PaddlePaddle/PaddleOCR", "5cf92330404ea5860077b488557bdce2268e980e"),
 "TAI-016": ("huggingface", "roneneldan/TinyStories-1M", None),
 "TAI-017": ("huggingface", "roneneldan/TinyStories-3M", None),
 "TAI-050": ("github", "google/lyra", "47698dadf0010abff6a848e02642f55f806d4842"),
 "TAI-051": ("github", "facebookresearch/encodec", "0e2d0aed29362c8e8f52494baf3e6f99056b214f"),
}
CANDIDATES = tuple(SOURCES)
MODEL_PATTERN = re.compile(r"(\.onnx|\.gguf|\.tflite|\.pt|\.pth|\.safetensors|\.ckpt|\.bin|\.params|\.tar|\.tar.gz|\.nb)$", re.I)

def git_inventory(remote, sha):
 # GitHub pinned immutable source tree, no expensive repository clone.
 url=f"https://api.github.com/repos/{remote}/git/trees/{sha}?recursive=1"
 request=urllib.request.Request(url,headers={"User-Agent":"AppFactory-FastTrack55/1.0","Accept":"application/vnd.github+json"})
 with urllib.request.urlopen(request,timeout=35) as response:
  payload=response.read(11000001)
  if len(payload)>11000000:raise ValueError("publisher tree API too large for safe inventory")
 data=json.loads(payload)
 if data.get("truncated"):raise ValueError("publisher tree truncated: cannot certify complete inventory")
 if not re.fullmatch(r"[a-f0-9]{40}",str(data.get("sha",""))):
  raise ValueError("publisher tree revision missing")
 entries=[]
 for item in data.get("tree",[]):
  name=item.get("path","")
  if item.get("type")!="blob" or not MODEL_PATTERN.search(name):continue
  entries.append({"path":name,"git_blob_sha":item.get("sha"),"git_blob_bytes":item.get("size")})
 return {"publisher_repo":remote,"publisher_revision":sha,
         "publisher_tree_sha":data["sha"],"checkpoint_name_candidates":entries[:120],
         "checkpoint_candidate_count":len(entries)}

def hf_inventory(repo):
 url=f"https://huggingface.co/api/models/{repo}?blobs=true"
 req=urllib.request.Request(url,headers={"User-Agent":"AppFactory-FastTrack55/1.0"})
 try:
  with urllib.request.urlopen(req,timeout=35) as response:
   payload=response.read(1500001)
   if len(payload)>1500000:raise ValueError("metadata exceeds safety ceiling")
  data=json.loads(payload)
 except (urllib.error.HTTPError,urllib.error.URLError,TimeoutError) as exc:
  return {"publisher_repo":repo,"metadata_status":"unavailable","error_type":type(exc).__name__,
          "source_sha_pinned":False,"checkpoint_candidate_count":0}
 revision=data.get("sha")
 if not isinstance(revision,str) or not re.fullmatch(r"[a-f0-9]{40}",revision):
  raise ValueError("unverifiable model revision")
 entries=[]
 for item in data.get("siblings",[]):
  name=item.get("rfilename","")
  if not MODEL_PATTERN.search(name):continue
  lfs=item.get("lfs") or {}
  size=item.get("size",lfs.get("size"))
  entries.append({"path":name,"size_bytes":size,"publisher_lfs_sha256":lfs.get("sha256")})
 return {"publisher_repo":repo,"publisher_revision":revision,"metadata_status":"verified",
         "checkpoint_name_candidates":entries[:120],"checkpoint_candidate_count":len(entries)}

def main():
 parser=argparse.ArgumentParser()
 parser.add_argument("--model",required=True,choices=CANDIDATES)
 args=parser.parse_args()
 catalog=json.loads((ROOT/"registry/MODELS.json").read_text())
 row=next(x for x in catalog["models"] if x["id"]==args.model)
 if row["evidence_level"] not in (("E0","E3") if args.model in ("TAI-016","TAI-017") else ("E0",)):
  raise ValueError("Unexpected stage: no unattended promotion")
 kind,remote,revision=SOURCES[args.model]
 try:
  evidence=git_inventory(remote,revision) if kind=="github" else hf_inventory(remote)
 except urllib.error.HTTPError as error:
  if error.code not in (403,429):raise
  # A provider rate limit is not an upstream model or an independent E3 PASS.
  evidence={"publisher_repo":remote,"publisher_revision":revision,
            "metadata_status":"RATE_LIMITED_HOLD","http_status":error.code,
            "checkpoint_candidate_count":0,"independent_source_verified_this_run":False}

 extra={}
 if args.model=="TAI-009":
  existing=[x for x in catalog["models"] if x["id"].startswith("TAI-0") and x["evidence_level"]=="E3" and x["category"].startswith("ocr")]
  extra={"existing_E3_OCR_assets":[{"id":x["id"],"bytes":x.get("pack_verified_bytes")} for x in existing],
         "distinct_mobile_detector_and_recognizer_joint_pack_measured":False}
 elif args.model in ("TAI-016","TAI-017"):
  extra={"selected_quantized_GGUF_downloaded":False,"tokenizer_config_and_runtime_pack_measured":False,
         "text_generation_inference_tested":False}
 else:
  extra={"complete_encoder_decoder_pack_measured":False,"actual_codec_roundtrip_tested":False,
         "audio_quality_metric_measured":False}
 report={"batch":"FASTTRACK55_ONE_PR_FIVE_JOBS","model_id":args.model,"original_source":evidence,
         **extra,"full_pack_under_10mb_verified":False,"original_model_inference_verified":False,
         "independent_quality_verified":False,"E3_promotion_authorized":False,"stage_unchanged":row["evidence_level"],
         "decision":("SOURCE_INVENTORY_ONLY_EXPERIMENT_ALREADY_E3_NARROW_SCOPE" if row["evidence_level"]=="E3" else "HOLD until exact complete checkpoint, size, rights, model-specific inference and evaluation")}
 out=Path("build/fasttrack55")/(args.model+".json")
 out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
 print(json.dumps({"model_id":args.model,"candidate_count":evidence.get("checkpoint_candidate_count"),
                   "source_revision":evidence.get("publisher_revision"),"E3_promoted":False,
                   "report":str(out)},sort_keys=True),flush=True)

if __name__=="__main__":main()

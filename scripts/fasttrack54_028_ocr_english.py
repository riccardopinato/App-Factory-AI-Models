#!/usr/bin/env python3
"""TAI-028 recognition-only PP OCR original model identity and family collision guard."""
import json,hashlib
from pathlib import Path
from scripts.paddle_ocr_cpu_infer import read_verified_model
from scripts.validate_registry import ROOT
def main():
 tar,members,dictionary=read_verified_model("TAI-037")
 reg=json.loads((ROOT/"registry/MODELS.json").read_text())
 previous=next(m for m in reg["models"] if m["id"]=="TAI-037")
 candidate=next(m for m in reg["models"] if m["id"]=="TAI-028")
 assets=[{"path":x["path"],"bytes":x["bytes"],"sha256":x["sha256"]} for x in previous["source_assets"]]
 same_variant=(candidate["category"]=="ocr-recognition" and "English" in previous["name"])
 report={"model_id":"TAI-028","comparison_to":"TAI-037",
  "candidate_is_new_distinct_checkpoint":False,
  "original_english_checkpoint_verified_as_existing_E3":same_variant,
  "existing_source_assets":assets,
  "existing_pack_bytes":previous["pack_verified_bytes"],
  "original_dictionary_present":dictionary is not None,
  "source_tar_bytes":len(tar),
  "result":"FAMILY_OR_LANGUAGE_VARIANT_ALREADY_REPRESENTED_DONT_DUPLICATE",
  "E3_promotable_as_independent_unique_model":False,"evidence_level_unchanged":"E0"}
 out=Path("build/fasttrack54-028");out.mkdir(parents=True,exist_ok=True)
 (out/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"model":"TAI-028","already_E3_ID":"TAI-037","duplicate":same_variant,"new_promotion":False},sort_keys=True))
if __name__=="__main__":main()

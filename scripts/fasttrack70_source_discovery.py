#!/usr/bin/env python3
"""FastTrack 7.0: verify 20 immutable Coral file listings without downloading weights.

Source discovery is NOT certification. Any metadata discrepancy fails closed.
"""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

MANIFEST=Path("research/fasttrack70_coral_candidates.json")
EXPECTED_REPO="google-coral/test_data"
CAP=10_000_000

def validate_document(d):
    records=d["records"]
    if d["source_commit"]!="104342d2d3480b3e66203073dac24f4e2dbb4c41" or len(records)!=20:
        raise ValueError("unexpected source cohort or mutable revision")
    if len({x["source_path"] for x in records})!=20 or len({x["discovery_id"] for x in records})!=20:
        raise ValueError("duplicated file or candidate ID")
    for x in records:
        if x["source_repo"]!=EXPECTED_REPO or x["source_commit"]!=d["source_commit"] or "/" in x["source_path"]:
            raise ValueError("unapproved source")
        if not (x["source_path"].endswith(".tflite") and 0<x["source_bytes"]<CAP):
            raise ValueError("source binary too large")
        if len(x["source_git_blob_sha1"])!=40:raise ValueError("missing exact blob")
    return records

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--offline",action="store_true")
    args=parser.parse_args()
    d=json.loads(MANIFEST.read_text())
    records=validate_document(d)
    checked=[]
    if not args.offline:
        url=f"https://api.github.com/repos/{EXPECTED_REPO}/contents/?ref={d['source_commit']}"
        req=urllib.request.Request(url,headers={"User-Agent":"AppFactory-TinyAI-FT70/1","Accept":"application/vnd.github+json"})
        with urllib.request.urlopen(req,timeout=60) as response:
            listing=json.load(response)
        byname={item["name"]:item for item in listing if item["type"]=="file"}
        for row in records:
            published=byname.get(row["source_path"])
            if not published or published["sha"]!=row["source_git_blob_sha1"] or published["size"]!=row["source_bytes"]:
                raise ValueError("frozen upstream source changed or metadata not found: "+row["source_path"])
            checked.append({"id":row["discovery_id"],"name":row["source_path"],
                            "bytes":row["source_bytes"],"upstream_git_blob_sha1":published["sha"],
                            "decision":"SOURCE_LISTING_PASS_BINARY_NOT_DOWNLOADED",
                            "quality_pass":False,"e3_promoted":False})
    report={"original_repo":EXPECTED_REPO,"commit":d["source_commit"],"count":len(records),
            "metadata_verification_executed":not args.offline,"source_listings_checked":len(checked),
            "selected_for_CPU":sum(x["selected_for_cpu_probe"] for x in records),
            "records":checked,"new_E3":0,
            "limits":"Git blob and size metadata only; no binary SHA256, labels, inference, accuracy or commercial approval."}
    out=Path("build/fasttrack70/discovery_20.json");out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("FASTTRACK70_SOURCE_DISCOVERY",json.dumps({k:report[k] for k in ("count","source_listings_checked","selected_for_CPU","new_E3")},sort_keys=True),flush=True)

if __name__=="__main__":main()

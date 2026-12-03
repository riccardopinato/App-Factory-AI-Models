#!/usr/bin/env python3
"""Measure complete, *unpacked* official PaddleOCR inference artifacts.

Discovery-only: no model inference, production rights or license certification.
A PASS result means source package integrity, not OCR working on Android.
"""
import argparse
import hashlib
import io
import json
import tarfile
import urllib.request
from urllib.parse import urlparse
from scripts.validate_registry import ROOT,MAX_BYTES

SOURCE_COMMIT="5cf92330404ea5860077b488557bdce2268e980e"
URLS={
    "TAI-027":"https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv4_mobile_det_infer.tar",
    "TAI-037":"https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/en_PP-OCRv4_mobile_rec_infer.tar",
}
EN_DICT_URL=f"https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/{SOURCE_COMMIT}/ppocr/utils/en_dict.txt"
MAX_TRANSPORT=25_000_000

def fetch(url, limit):
    parsed=urlparse(url)
    if parsed.scheme!="https" or parsed.hostname not in ("paddle-model-ecology.bj.bcebos.com","raw.githubusercontent.com"):
        raise ValueError("unapproved official source host")
    req=urllib.request.Request(url,headers={"User-Agent":"AppFactoryTinyAI-OCRProvenance/1.0"})
    with urllib.request.urlopen(req,timeout=60) as response:
        final=urlparse(response.geturl())
        if final.scheme!="https" or final.hostname!=parsed.hostname:
            raise ValueError("source redirected outside pinned host")
        payload=response.read(limit+1)
    if not payload or len(payload)>limit:
        raise ValueError("empty or beyond bounded transport payload")
    return payload

def inspect_archive(data):
    members=[]
    try:
        tar=tarfile.open(fileobj=io.BytesIO(data),mode="r:*")
    except tarfile.TarError as e:
        raise ValueError("official model source does not contain a readable TAR") from e
    with tar:
        seen=set()
        for m in tar.getmembers():
            if m.issym() or m.islnk() or m.isdev():
                raise ValueError("unsafe archive link/device")
            if m.isdir():continue
            if not m.isfile():
                raise ValueError("unexpected archive object")
            from pathlib import PurePosixPath
            p=PurePosixPath(m.name)
            if p.is_absolute() or ".." in p.parts or "\\" in m.name:
                raise ValueError("archive path traversal")
            if m.name in seen:
                raise ValueError("duplicate archive member name")
            seen.add(m.name)
            if m.size<0 or m.size>MAX_BYTES:
                raise ValueError("unexpected file size")
            members.append({"path":m.name,"bytes":m.size})
            if len(members)>30:
                raise ValueError("unexpectedly large model file count")
    if not members:
        raise ValueError("empty model archive")
    return members

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id",required=True,choices=list(URLS))
    parser.add_argument("--expected-archive-sha256")
    parser.add_argument("--expected-dict-sha256")
    parser.add_argument("--observe-unpinned",action="store_true")
    args=parser.parse_args()
    if not args.observe_unpinned and not args.expected_archive_sha256:
        parser.error("checksum pin or explicit discovery required")
    model=next(m for m in json.loads((ROOT/"registry/MODELS.json").read_text())["models"] if m["id"]==args.model_id)
    if model.get("source_artifact_url")!=URLS[args.model_id]:
        raise ValueError("catalog source URL mismatch")
    blob=fetch(URLS[args.model_id],MAX_TRANSPORT)
    digest=hashlib.sha256(blob).hexdigest()
    if args.expected_archive_sha256 and digest!=args.expected_archive_sha256:
        raise ValueError("official PaddleOCR archive digest mismatch")
    members=inspect_archive(blob)
    dictionary=None
    if args.model_id=="TAI-037":
        d=fetch(EN_DICT_URL,50_000)
        dictsha=hashlib.sha256(d).hexdigest()
        if args.expected_dict_sha256 and args.expected_dict_sha256!=dictsha:
            raise ValueError("OCR English character dictionary changed")
        dictionary={"path":"PaddleOCR/ppocr/utils/en_dict.txt","bytes":len(d),"sha256":dictsha}
    full_bytes=sum(m["bytes"] for m in members)+(dictionary["bytes"] if dictionary else 0)
    status="SOURCE_PACK_WITHIN_STRICT_10MB_NOT_INFERENCE" if full_bytes<MAX_BYTES else "HOLD_FULL_UNPACKED_PACK_TOO_LARGE"
    print(json.dumps({
        "result":status,"model_id":args.model_id,"official_archive_url":URLS[args.model_id],
        "archive_transport_bytes":len(blob),"archive_sha256":digest,
        "unpacked_assets":members,"dictionary":dictionary,
        "complete_unpacked_bytes":full_bytes,"strict_max_bytes_exclusive":MAX_BYTES,
        "real_ocr_inference_executed":False,"android_device_tested":False,
        "model_rights_cleared":False,"candidate_stage":"E0_PROVENANCE_DISCOVERY_ONLY"
    },sort_keys=True),flush=True)

if __name__=="__main__":
    main()

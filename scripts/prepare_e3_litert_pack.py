#!/usr/bin/env python3
"""Materialize EXISTING certified E3 original model files for the Flutter LiteRT bridge.

TAI-008: exact two-file original Google Coral checkpoint+labels via existing pinned-source fetcher.
TAI-047: exact original TFHub MoveNet checkpoint. No weights committed or published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from scripts.fetch_source_pack import build_from_catalog
from scripts.validate_registry import ROOT

POSE_URL = "https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/tflite/int8/4?lite-format=tflite"
POSE_SHA = "cd7cc22fa946e5d146a7b98d496853e1923e22828d3972d579973f27f91bb105"
POSE_SIZE = 2894840


def checked_bytes(blob: bytes, size: int, sha256: str):
    if len(blob) != size or hashlib.sha256(blob).hexdigest() != sha256:
        raise ValueError("model bytes do not match independently recorded E3 original source")
    return blob


def prepare(model_id: str, out_dir: Path):
    models = {m["id"]: m for m in json.loads((ROOT / "registry/MODELS.json").read_text())["models"]}
    entry = models[model_id]
    if entry["evidence_level"] != "E3":
        raise ValueError("source is not registered at E3")
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / model_id
    if target.exists():
        raise ValueError("target exists; avoid silently reusing unverified assets")
    if model_id == "TAI-008":
        source = out_dir / ".source-tai008"
        if source.exists():
            raise ValueError("staging path exists")
        try:
            build_from_catalog("TAI-008", source)
            model = (source / "assets/mobilenet_v2_1.0_224_quant.tflite").read_bytes()
            labels = (source / "assets/imagenet_labels.txt").read_bytes()
            actual = entry["source_assets"]
            checked_bytes(model, actual[0]["bytes"], actual[0]["sha256"])
            checked_bytes(labels, actual[1]["bytes"], actual[1]["sha256"])
            pack = {
                "id":model_id, "model_file":"model.tflite",
                "model_sha256":actual[0]["sha256"], "model_bytes":len(model),
                "label_file":"imagenet_labels.txt", "label_sha256":actual[1]["sha256"],
                "source": "google-coral/edgetpu exact immutable upstream pack",
            }
            with tempfile.TemporaryDirectory(prefix=".e3-lite-",dir=out_dir) as d:
                stage=Path(d)
                (stage/"model.tflite").write_bytes(model)
                (stage/"imagenet_labels.txt").write_bytes(labels)
                (stage/"app-pack.json").write_text(json.dumps(pack,indent=2)+"\n")
                os.replace(stage,target)
        finally:
            shutil.rmtree(source, ignore_errors=True)
    elif model_id == "TAI-047":
        req=urllib.request.Request(POSE_URL,headers={"User-Agent":"AppFactory-TinyAI-E3-LiteRT/1"})
        with urllib.request.urlopen(req,timeout=80) as response:
            landing=urlparse(response.geturl())
            if landing.scheme!="https" or landing.hostname not in ("tfhub.dev","storage.googleapis.com"):
                raise ValueError("unapproved official source redirect")
            model=response.read(POSE_SIZE+1)
        checked_bytes(model,POSE_SIZE,POSE_SHA)
        if entry["pack_sha256"]!=POSE_SHA:
            raise ValueError("catalog evidence changed")
        with tempfile.TemporaryDirectory(prefix=".e3-lite-",dir=out_dir) as d:
            stage=Path(d)
            (stage/"model.tflite").write_bytes(model)
            (stage/"app-pack.json").write_text(json.dumps({
                "id":model_id,"model_file":"model.tflite","model_sha256":POSE_SHA,
                "model_bytes":POSE_SIZE,"source":POSE_URL},indent=2)+"\n")
            os.replace(stage,target)
    else:
        raise ValueError("unsupported model id")
    return target


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model-id",required=True,choices=["TAI-008","TAI-047"])
    parser.add_argument("--output-dir",required=True,type=Path)
    p=parser.parse_args()
    dest=prepare(p.model_id,p.output_dir)
    print("EXISTING_E3_LITERT_APP_PACK_SHA256_PASS",dest)


if __name__=="__main__":
    main()

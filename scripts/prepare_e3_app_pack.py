#!/usr/bin/env python3
"""Materialize EXISTING pinned E3 model source assets for app builds.

Usage:
    python3 -m scripts.prepare_e3_app_pack --list
    python3 -m scripts.prepare_e3_app_pack --model-id TAI-035 --output-dir build/app-models

Downloads exclusively allowlisted publisher file URLs, SHA-256 and size checks,
stages atomically, never overwrites an asset with an unverified download.
This is asset preparation, NOT Android integration, E4 or license clearance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

from scripts.validate_registry import ROOT

INDEX = ROOT / "integration" / "E3_QUICKSTART_PACKS.json"
CATALOG = ROOT / "registry" / "MODELS.json"
ALLOW_HOSTS = {"storage.googleapis.com", "dl.fbaipublicfiles.com"}
LIMIT = 10_000_000


def catalog_entries():
    manifest = json.loads(INDEX.read_text(encoding="utf-8"))
    models = {x["id"]: x for x in json.loads(CATALOG.read_text(encoding="utf-8"))["models"]}
    if manifest["model_count"] != len(manifest["records"]):
        raise ValueError("app pack manifest count mismatch")
    entries = {}
    seen = set()
    for entry in manifest["records"]:
        key = entry["id"]
        if key in seen or not re.fullmatch(r"TAI-\d{3}", key):
            raise ValueError("duplicate or unsafe ID")
        seen.add(key)
        model = models.get(key)
        if model is None or model["evidence_level"] != "E3":
            raise ValueError("no original E3 evidence for " + key)
        if entry["evidence_level"] != "E3" or entry["readiness"] != "VERIFIED_SOURCE_PACK_ONLY_NOT_ANDROID_INTEGRATED":
            raise ValueError("unsafe readiness claim")
        asset = entry["asset"]
        if not (re.fullmatch(r"[a-f0-9]{64}", asset["sha256"])
                and type(asset["bytes"]) is int and 0 < asset["bytes"] < LIMIT):
            raise ValueError("unpinned or oversized source asset")
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", asset["filename"]):
            raise ValueError("unsafe asset filename")
        url = urllib.parse.urlsplit(asset["source_url"])
        if url.scheme != "https" or url.netloc not in ALLOW_HOSTS or url.username or url.password or url.query or url.fragment:
            raise ValueError("publisher URL must be allowlisted HTTPS")
        canonical = model["source_assets"]
        if len(canonical) != 1 or (canonical[0]["bytes"], canonical[0]["sha256"]) != (asset["bytes"], asset["sha256"]):
            raise ValueError("not exact registered source bytes")
        if model.get("source_artifact_url") != asset["source_url"]:
            raise ValueError("not exact registered source URL")
        entries[key] = entry
    return entries


def fetch_verified(entry):
    asset = entry["asset"]
    request = urllib.request.Request(asset["source_url"], headers={"User-Agent": "AppFactory-E3-Integrate/1"})
    with urllib.request.urlopen(request, timeout=90) as response:
        actual = urllib.parse.urlsplit(response.geturl())
        if actual.scheme != "https" or actual.netloc not in ALLOW_HOSTS:
            raise ValueError("unapproved publisher redirect")
        payload = response.read(asset["bytes"] + 1)
    if len(payload) != asset["bytes"] or hashlib.sha256(payload).hexdigest() != asset["sha256"]:
        raise ValueError("source binary changed: size or SHA256 mismatch")
    return payload


def materialize(model_id, output_dir):
    entry = catalog_entries()[model_id]
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / model_id
    if target.exists():
        # Fully verify existing cache; don't overwrite a different file.
        existing = target / entry["asset"]["filename"]
        if not existing.is_file() or existing.stat().st_size != entry["asset"]["bytes"]:
            raise ValueError("cache is incomplete: " + str(target))
        if hashlib.sha256(existing.read_bytes()).hexdigest() != entry["asset"]["sha256"]:
            raise ValueError("cached asset SHA mismatch: " + str(existing))
        return target
    payload = fetch_verified(entry)
    with tempfile.TemporaryDirectory(prefix=".e3-stage-", dir=root) as temp:
        stage = Path(temp)
        filename = entry["asset"]["filename"]
        (stage / filename).write_bytes(payload)
        manifest = {
            "id": model_id,
            "task": entry["task"],
            "runtime": entry["runtime"],
            "model_file": filename,
            "model_sha256": entry["asset"]["sha256"],
            "model_bytes": entry["asset"]["bytes"],
            "license_status": entry["license_status"],
            "verification": "SOURCE_BYTES_SHA256_PASS",
            "android_device_tested": False,
            "consumer_integrated": False,
            "redistribution_authorized": False,
            "next_gate": "native adapter + permissions + license review + Android ARM64 test",
        }
        (stage / "app-pack.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        os.replace(stage, target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true")
    group.add_argument("--model-id", choices=sorted(catalog_entries()))
    parser.add_argument("--output-dir")
    opts = parser.parse_args()
    entries = catalog_entries()
    if opts.list:
        for id, entry in sorted(entries.items()):
            print(f"{id} {entry['task']} {entry['asset']['bytes']}B {entry['license_status']}")
        return
    if not opts.output_dir:
        parser.error("--output-dir required")
    target = materialize(opts.model_id, opts.output_dir)
    print("VERIFIED_E3_SOURCE_APP_PACK_READY", target)


if __name__ == "__main__":
    main()

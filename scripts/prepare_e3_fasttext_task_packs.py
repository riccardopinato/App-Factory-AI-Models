#!/usr/bin/env python3
"""Materialize previously trained exact E3 fastText .ftz from GitHub Actions artifacts.

GitHub artifact retention is finite. A missing/expired artifact is a HARD failure;
never substitute a retrained/unverified checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from scripts.validate_registry import ROOT

ARTIFACTS = {
    "TAI-025": 15777683631,
    "TAI-026": 15778202488,
}


def prepare(model_id: str, output_dir: Path, token: str, artifact_dir: Path | None = None):
    model = next(m for m in json.loads((ROOT / "registry/MODELS.json").read_text())["models"]
                 if m["id"] == model_id)
    evidence = model["certification_evidence"]
    size = int(evidence["checkpoint_bytes"])
    sha = evidence["checkpoint_sha256"]
    if model["evidence_level"] != "E3" or size <= 0 or size >= 10_000_000 or len(sha) != 64:
        raise ValueError("Missing canonical E3 checkpoint proof")
    url = f"https://api.github.com/repos/riccardopinato/App-Factory-AI-Models/actions/artifacts/{ARTIFACTS[model_id]}/zip"
    matched = []
    if artifact_dir is not None:
        # gh run download extracts historical files. Validate every exact .ftz
        # and accept ONLY the one matching the independently registered hash.
        root = Path(artifact_dir).resolve()
        if not root.is_dir():
            raise ValueError("Artifact directory unavailable")
        for path in root.rglob("*.ftz"):
            if not path.is_file() or path.stat().st_size != size:
                continue
            checkpoint = path.read_bytes()
            if hashlib.sha256(checkpoint).hexdigest() == sha:
                matched.append(checkpoint)
    else:
        if not token:
            raise ValueError("GITHUB_TOKEN with actions:read permission required")
        request = urllib.request.Request(url, headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "AppFactory-TinyAI-E3-Existing-Checkpoint/1",
        })
        with urllib.request.urlopen(request, timeout=90) as response:
            if not response.geturl().startswith("https://"):
                raise ValueError("Artifact redirected to non-HTTPS")
            archive = response.read(3_000_000)
        if len(archive) >= 3_000_000:
            raise ValueError("Unexpectedly oversized Actions artifact ZIP")
        with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
            for member in zipped.infolist():
                if member.is_dir() or not member.filename.lower().endswith(".ftz"):
                    continue
                if member.file_size != size:
                    continue
                checkpoint = zipped.read(member)
                if hashlib.sha256(checkpoint).hexdigest() == sha:
                    matched.append(checkpoint)
    if len(matched) != 1:
        raise ValueError("Expected EXACTLY ONE original E3 .ftz matching registry SHA256")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / model_id
    if target.exists():
        raise ValueError("Model folder already exists; use fresh output path")
    with tempfile.TemporaryDirectory(prefix=".e3-ftz-",dir=output_dir) as d:
        folder = Path(d)
        (folder / "model.ftz").write_bytes(matched[0])
        (folder / "app-pack.json").write_text(json.dumps({
            "modelId": model_id,
            "model_file": "model.ftz",
            "bytes": size,
            "sha256": sha,
            "original_E3": True,
            "source": url,
            "android_E4": False,
            "consumer_integrated": False,
            "redistribution_authorized": False,
        }, indent=2)+"\n")
        os.replace(folder, target)
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", choices=sorted(ARTIFACTS),required=True)
    p.add_argument("--output-dir", type=Path,required=True)
    p.add_argument("--artifact-dir",type=Path)
    args = p.parse_args()
    print("ORIGINAL_FASTTEXT_E3_ARTIFACT_SHA256_PASS",
          prepare(args.model_id,args.output_dir,os.environ.get("GITHUB_TOKEN",""),args.artifact_dir))

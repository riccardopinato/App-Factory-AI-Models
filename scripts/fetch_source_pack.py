#!/usr/bin/env python3
"""Fetch ONLY a pinned source-declared model pack; verify Git blob identities.
No runtime inference, license grant, or app integration is implied.
"""
import argparse
import hashlib
import json
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath

from scripts.pack_store import LIMIT, read_manifest, verify_files
from scripts.validate_registry import ROOT


class SourceMismatch(ValueError):
    pass


def verify_git_blob(data: bytes, expected_hex: str, expected_bytes: int):
    if len(data) != expected_bytes:
        raise SourceMismatch("wrong upstream asset size")
    payload = b"blob " + str(len(data)).encode("ascii") + b"\x00" + data
    digest = hashlib.sha1(payload).hexdigest()
    if digest != expected_hex:
        raise SourceMismatch("upstream Git blob SHA-1 mismatch")
    return hashlib.sha256(data).hexdigest()


def source_url(repo: str, commit: str, path: str):
    if not re.fullmatch(r"[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+", repo):
        raise SourceMismatch("invalid source repository")
    if not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise SourceMismatch("unpinned source revision")
    p = PurePosixPath(path)
    if p.is_absolute() or any(x in (".", "..", "") for x in path.split("/")) or "\\" in path:
        raise SourceMismatch("unsafe source path")
    return f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"


def build_from_catalog(model_id, output_dir):
    catalog = json.loads((ROOT / "registry" / "MODELS.json").read_text(encoding="utf-8"))
    model = next((m for m in catalog["models"] if m["id"] == model_id), None)
    if not model or model["evidence_level"] not in ("E1", "E2", "E3", "E4", "E5"):
        raise SourceMismatch("only E1+ pinned-source models can be fetched")
    source_repo = model["source_repo"]
    source_commit = model["source_commit"]
    source_assets = model["source_assets"]
    if sum(a["bytes"] for a in source_assets) >= LIMIT:
        raise SourceMismatch("source pack too large")
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise SourceMismatch("output must not already exist")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".tinyai-", dir=output_dir.parent))
    try:
        assets = []
        for asset in source_assets:
            url = source_url(source_repo, source_commit, asset["path"])
            # Fixed GitHub host, immutable commit and byte ceiling. Never follow untrusted URL from catalog.
            with urllib.request.urlopen(url, timeout=30) as stream:
                downloaded = stream.read(asset["bytes"] + 1)
            sha256 = verify_git_blob(downloaded, asset["git_blob_sha"], asset["bytes"])
            if asset.get("sha256") and asset["sha256"] != sha256:
                raise SourceMismatch("upstream asset SHA-256 does not match registered evidence")
            local_rel = "assets/" + Path(asset["path"]).name
            dest = stage / local_rel
            if dest.exists():
                raise SourceMismatch("filename collision in model pack")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(downloaded)
            assets.append({"path": local_rel, "bytes": len(downloaded), "sha256": sha256})
        manifest = {"pack_id": model_id.lower(), "version": source_commit, "assets": assets}
        (stage / "pack.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        verify_files(read_manifest(stage / "pack.json"), stage)
        stage.rename(output_dir)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    m = build_from_catalog(args.model_id, args.output_dir)
    print("PINNED_GIT_BLOBS_AND_PACK_SHA256_VERIFIED")
    print(json.dumps({"pack_id": m["pack_id"], "size_bytes": sum(x["bytes"] for x in m["assets"]),
                      "asset_sha256": {a["path"]: a["sha256"] for a in m["assets"]}}, sort_keys=True))


if __name__ == "__main__":
    main()

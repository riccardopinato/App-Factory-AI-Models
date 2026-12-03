#!/usr/bin/env python3
"""Verified offline model-pack activation. NOT an inference runtime."""
import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath

LIMIT = 10_000_000


class InvalidPack(ValueError):
    pass


def read_manifest(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for name in ("pack_id", "version"):
        value = data.get(name)
        if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,80}", value) or value in {".", ".."}:
            raise InvalidPack(f"invalid {name}")
    assets = data.get("assets")
    if not isinstance(assets, list) or not assets:
        raise InvalidPack("assets required")
    total = 0
    seen = set()
    for asset in assets:
        rel = asset.get("path", "")
        p = PurePosixPath(rel) if isinstance(rel, str) else PurePosixPath("/")
        if p.is_absolute() or not rel or "\\" in rel or any(part in ("", ".", "..") for part in rel.split("/")):
            raise InvalidPack(f"unsafe asset path: {rel!r}")
        if rel in seen:
            raise InvalidPack(f"duplicate asset path: {rel}")
        seen.add(rel)
        size = asset.get("bytes")
        if type(size) is not int or size <= 0:
            raise InvalidPack("asset bytes must be positive integer")
        if not re.fullmatch(r"[a-f0-9]{64}", str(asset.get("sha256", ""))):
            raise InvalidPack("asset sha256 invalid")
        total += size
    if total >= LIMIT:
        raise InvalidPack("full pack >= 10,000,000 bytes")
    return data


def verify_files(manifest, source_dir):
    source_dir = Path(source_dir).resolve()
    for asset in manifest["assets"]:
        file_path = source_dir.joinpath(*asset["path"].split("/"))
        if not file_path.resolve().is_relative_to(source_dir):
            raise InvalidPack("source path escape")
        if not file_path.is_file():
            raise InvalidPack(f"missing asset {asset['path']}")
        digest = hashlib.sha256()
        size = 0
        with file_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                size += len(chunk)
                digest.update(chunk)
        if size != asset["bytes"] or digest.hexdigest() != asset["sha256"]:
            raise InvalidPack(f"size or SHA-256 mismatch for {asset['path']}")
    return True


def install(manifest_file, source_dir, store_dir):
    manifest = read_manifest(manifest_file)
    verify_files(manifest, source_dir)
    store = Path(store_dir).resolve()
    pack_root = store / manifest["pack_id"]
    versions = pack_root / "versions"
    target = versions / manifest["version"]
    versions.mkdir(parents=True, exist_ok=True)
    # Reject overwriting a version; content-addressed updates use a new version.
    if target.exists():
        verify_files(manifest, target)
    else:
        stage = Path(tempfile.mkdtemp(prefix=".staged-", dir=versions))
        try:
            for asset in manifest["assets"]:
                source = Path(source_dir).resolve().joinpath(*asset["path"].split("/"))
                dest = stage.joinpath(*asset["path"].split("/"))
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)
            verify_files(manifest, stage)
            (stage / "pack.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            os.replace(stage, target)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    # Atomic pointer swap occurs only after new version verified.
    pack_root.mkdir(parents=True, exist_ok=True)
    temp_name = pack_root / "active.json.tmp"
    try:
        temp_name.write_text(json.dumps({"pack_id": manifest["pack_id"], "version": manifest["version"]}) + "\n", encoding="utf-8")
        os.replace(temp_name, pack_root / "active.json")
    finally:
        if temp_name.exists():
            temp_name.unlink()
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify", "install"])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--store-dir")
    opts = parser.parse_args()
    man = read_manifest(opts.manifest)
    if opts.command == "verify":
        verify_files(man, opts.source_dir)
        print("PACK_SHA256_VERIFIED")
    else:
        if not opts.store_dir:
            parser.error("--store-dir required for install")
        print(f"PACK_READY_AT {install(opts.manifest, opts.source_dir, opts.store_dir)}")


if __name__ == "__main__":
    main()

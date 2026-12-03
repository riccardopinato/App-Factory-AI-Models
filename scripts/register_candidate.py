#!/usr/bin/env python3
"""Append-only intake for future TinyAI user proposals; never auto-certify."""
import argparse
import json
import os
import re
import tempfile
import unicodedata
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from scripts.validate_registry import ROOT, validate

REGISTRY = ROOT / "registry" / "MODELS.json"


def key(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def register(data, *, name, source_url, category, applications=(), notes="", origin="user proposal"):
    name = " ".join(name.split())
    if not name or len(name) > 160 or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", category):
        raise ValueError("name or category invalid")
    parsed = urlsplit(source_url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or any(ch.isspace() for ch in source_url):
        raise ValueError("source URL must be a public HTTPS source without credentials")
    if len(source_url) > 1200 or len(notes) > 2000:
        raise ValueError("input too long")
    # Keep distinct variants from the same upstream repository, but not an exact
    # name duplicate or name that equals an existing alias.
    requested = key(name)
    for model in data["models"]:
        labels = [model["name"], *model.get("aliases", [])]
        if requested in {key(text) for text in labels}:
            return False, model["id"]
    next_num = 1 + max(int(m["id"].split("-")[1]) for m in data["models"])
    model_id = f"TAI-{next_num:03}"
    apps = list(dict.fromkeys(x.strip() for x in applications if x.strip()))
    data["models"].append({
        "id": model_id,
        "name": name,
        "category": category,
        "source_url": source_url,
        "license": "unknown",
        "license_status": "unreviewed",
        "evidence_level": "E0",
        "size_note": notes or "New user proposal; exact checkpoint and complete asset size not yet verified",
        "app_candidates": apps,
        "pack_verified_bytes": None,
        "pack_sha256": None,
        "inference_tested": False,
        "device_tested": False,
        "consumer_integrated": False,
        "catalog_status": "candidate",
        "created_at": date.today().isoformat(),
        "origin": origin,
        "kind": "unverified_user_proposal",
    })
    errors = validate(data)
    if errors:
        raise ValueError("; ".join(errors))
    return True, model_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--category", default="unclassified")
    parser.add_argument("--app", action="append", default=[])
    parser.add_argument("--notes", default="")
    parser.add_argument("--origin", default="user proposal")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    created, model_id = register(data, name=args.name, source_url=args.source_url,
                                 category=args.category, applications=args.app, notes=args.notes,
                                 origin=args.origin)
    if created and not args.dry_run:
        # Atomic file replacement only; PR review and GitHub branch concurrency
        # are still required before main can change.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=REGISTRY.parent,
                                         prefix=".registry-", suffix=".tmp", delete=False) as out:
            staged = Path(out.name)
            json.dump(data, out, ensure_ascii=False, indent=2)
            out.write("\n")
        os.replace(staged, REGISTRY)
    print(json.dumps({"id": model_id, "created": created, "written": created and not args.dry_run,
                      "evidence_level": "E0" if created else "existing"}, sort_keys=True))


if __name__ == "__main__":
    main()

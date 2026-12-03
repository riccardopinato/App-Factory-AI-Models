#!/usr/bin/env python3
"""Fail CI if a PR removes or silently rewrites a registered candidate."""
import argparse
import json
import subprocess
from scripts.validate_registry import ROOT


def compare(before, after):
    previous = {m["id"]: m for m in before["models"]}
    current = {m["id"]: m for m in after["models"]}
    problems = []
    grade = {f"E{i}": i for i in range(6)}
    for mid, old in previous.items():
        new = current.get(mid)
        if new is None:
            problems.append(f"{mid}: registered proposal deleted")
            continue
        if new["name"] != old["name"] and old["name"] not in new.get("aliases", []):
            problems.append(f"{mid}: renamed without preserving prior name as alias")
        if grade.get(new["evidence_level"], -1) < grade.get(old["evidence_level"], 0):
            problems.append(f"{mid}: evidence grade downgraded")
        for field in ("pack_sha256", "source_commit", "source_sha256"):
            if old.get(field) is not None and old.get(field) != new.get(field):
                problems.append(f"{mid}: changed immutable {field} (create new version entry)")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", required=True)
    args = parser.parse_args()
    old_blob = subprocess.check_output(
        ["git", "show", f"{args.baseline_ref}:registry/MODELS.json"],
        cwd=ROOT, text=True)
    before = json.loads(old_blob)
    after = json.loads((ROOT / "registry" / "MODELS.json").read_text())
    issues = compare(before, after)
    if issues:
        raise SystemExit("\n".join(issues))
    print(f"CATALOG_APPEND_ONLY_PASS preserved={len(before['models'])} current={len(after['models'])}")


if __name__ == "__main__":
    main()

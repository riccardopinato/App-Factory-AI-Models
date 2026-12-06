#!/usr/bin/env python3
"""FastTrack 6.9: schedule only experiments invalidated by changed source.

This is a cost/time routing gate, NOT an E3 quality gate. Unknown executable
sources fail safe by running BOTH lanes. Documentation, tests and registry
changes run cheap validation only, not the expensive training/audio jobs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

LANES = ("TAI-007", "TAI-020")
DEPENDENCIES = {
    "scripts/fasttrack68_tai007_reference_comparison.py": ("TAI-007",),
    "scripts/fasttrack68_tai020_denoising.py": ("TAI-020",),
    "scripts/fasttrack67_yamnet_exact_google_frontend.py": ("TAI-007",),
    "scripts/fasttrack61_yamnet_int8_original.py": ("TAI-007",),
    "scripts/yamnet_real_audio_probe.py": ("TAI-007",),
    "scripts/fasttrack56_har_int8.py": ("TAI-020",),
    "scripts/fasttrack49_wake_original_frontend.py": ("TAI-007",),
}
GLOBAL = {
    ".github/workflows/fasttrack68-tai020-tai007.yml",
    "scripts/fasttrack69_select_lanes.py",
}
IGNORED_PREFIX = ("docs/", "tests/", "registry/", "reports/")
IGNORED_EXACT = {"README.md", "AGENTS.md"}


def select(paths: list[str], manual: str | None = None) -> tuple[list[str], dict[str, list[str]]]:
    if manual is not None:
        manual = manual.strip().upper()
        if manual == "ALL":
            return list(LANES), {m: ["manual:all"] for m in LANES}
        if manual not in LANES:
            raise ValueError(f"manual selection must be one of {LANES} or all")
        return [manual], {manual: ["manual:targeted"]}
    changed = {p.strip().replace("\\", "/") for p in paths if p.strip()}
    if not changed:
        return [], {}
    if changed & GLOBAL:
        return list(LANES), {m: sorted(changed & GLOBAL) for m in LANES}
    reasons = {m: [] for m in LANES}
    for path in sorted(changed):
        if path in DEPENDENCIES:
            for model in DEPENDENCIES[path]:
                reasons[model].append(path)
        elif path in IGNORED_EXACT or path.startswith(IGNORED_PREFIX):
            continue
        else:
            return list(LANES), {m: [f"unrecognized-source:{path}"] for m in LANES}
    return [m for m in LANES if reasons[m]], {m: reasons[m] for m in LANES if reasons[m]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--event", required=True, choices=("pull_request", "workflow_dispatch"))
    p.add_argument("--changed-files-file", type=Path)
    p.add_argument("--manual", default="all")
    p.add_argument("--github-output", type=Path)
    args = p.parse_args()
    if args.event == "pull_request":
        if args.changed_files_file is None or not args.changed_files_file.is_file():
            raise ValueError("actual git base-to-head changed-files list is mandatory")
        chosen, reasons = select(args.changed_files_file.read_text().splitlines())
    else:
        chosen, reasons = select([], manual=args.manual)
    payload = {
        "selected": chosen,
        "reasons": reasons,
        "tai007": "true" if "TAI-007" in chosen else "false",
        "tai020": "true" if "TAI-020" in chosen else "false",
        "count": len(chosen),
        "gate": "SCHEDULING_ONLY_NO_PROMOTION",
    }
    print(json.dumps(payload, sort_keys=True))
    if args.github_output:
        with args.github_output.open("a", encoding="utf-8") as f:
            for k in ("tai007", "tai020", "count"):
                f.write(f"{k}={payload[k]}\n")


if __name__ == "__main__":
    main()

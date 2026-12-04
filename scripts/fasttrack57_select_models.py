#!/usr/bin/env python3
"""FastTrack 5.7: decide exactly which of the five original model jobs need rerunning.

Selection is scheduling only, NEVER a model certification or a reusable evidence PASS.
Unchanged models retain their previously PINNED exact-head CI evidence in registry;
changed models must re-run and produce new quality reports before any promotion.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MODELS=("TAI-012","TAI-018","TAI-020","TAI-021","TAI-023")
DEPENDENCIES={
    "scripts/fasttrack56_tabular_real.py":("TAI-012","TAI-018"),
    "scripts/fasttrack56_har_int8.py":("TAI-020","TAI-023"),
    "scripts/fasttrack56_keyword_int8.py":("TAI-021",),
}
GLOBAL_FILES={
    ".github/workflows/fasttrack56-five-real-models.yml",
    "scripts/fasttrack57_select_models.py",
}
IGNORED_PREFIXES=("docs/","tests/","reports/","registry/")
IGNORED_FILES={"README.md"}

def select_from_paths(paths: list[str]) -> tuple[list[str],dict[str,list[str]]]:
    """Conservative path routing; unknown implementation paths rerun all five."""
    changed={p.strip().replace("\\","/") for p in paths if p.strip()}
    if not changed:
        return [],{}
    if changed & GLOBAL_FILES:
        cause=sorted(changed & GLOBAL_FILES)
        return list(MODELS),{model:cause for model in MODELS}
    hits={model:[] for model in MODELS}
    for path in sorted(changed):
        if path in DEPENDENCIES:
            for model in DEPENDENCIES[path]:
                hits[model].append(path)
        elif path in IGNORED_FILES or path.startswith(IGNORED_PREFIXES):
            continue
        else:
            # Unknown source, tooling, changed shared contract: fail open on work
            # (re-run all), but never "pass" a certification without the run.
            return list(MODELS),{model:[f"unrecognized:{path}"] for model in MODELS}
    return [model for model in MODELS if hits[model]],{
        model:hits[model] for model in MODELS if hits[model]
    }

def select_manual(value: str) -> tuple[list[str],dict[str,list[str]]]:
    if not value.strip() or value.strip().lower()=="all":
        return list(MODELS),{model:["explicit-manual-all"] for model in MODELS}
    requested=[s.strip().upper() for s in value.split(",")]
    if not requested or any(s not in MODELS for s in requested):
        raise ValueError(f"Unknown model ID; allowed: {', '.join(MODELS)}")
    if len(set(requested))!=len(requested):
        raise ValueError("Duplicate model ID in manual selection")
    return [m for m in MODELS if m in requested],{
        m:["explicit-manual-model"] for m in MODELS if m in requested
    }

def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--event",choices=("pull_request","workflow_dispatch"),required=True)
    parser.add_argument("--changed-files-file",type=Path)
    parser.add_argument("--manual-models",default="all")
    parser.add_argument("--github-output",type=Path)
    args=parser.parse_args()
    if args.event=="workflow_dispatch":
        selected,reasons=select_manual(args.manual_models)
    else:
        if args.changed_files_file is None or not args.changed_files_file.exists():
            raise ValueError("A PR must supply the actual base-vs-HEAD git diff")
        selected,reasons=select_from_paths(
            args.changed_files_file.read_text(encoding="utf-8").splitlines()
        )
    payload={"matrix":{"model":selected},"count":len(selected),
             "selected_models":selected,"reasons":reasons,
             "evidence_reuse_policy":"ONLY unchanged previous source+pack SHA and passing recorded CI, no implicit promotion"}
    print(json.dumps(payload,sort_keys=True))
    if args.github_output:
        with args.github_output.open("a",encoding="utf-8") as f:
            f.write("matrix="+json.dumps(payload["matrix"],separators=(",",":"))+"\n")
            f.write("count="+str(payload["count"])+"\n")
            f.write("selected="+",".join(selected)+"\n")

if __name__=="__main__":
    main()

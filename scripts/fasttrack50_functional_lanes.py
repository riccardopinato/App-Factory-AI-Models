#!/usr/bin/env python3
"""Fast Track IA 5.0: deterministic *functional* lanes, one immutable model ID each.

This is scheduling and evidence routing; NEVER auto-promotes E grades, marks
Android successful, authorizes licensing, or runs unreviewed E0 model assets.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.fasttrack49_certification import build, check_lane, LOCK, REGISTRY
from scripts.validate_registry import ROOT

REPORT = ROOT / "reports" / "FASTTRACK50_FUNCTIONAL_LANES.json"
LANES = ("vision", "audio", "text", "ocr", "generative", "sensor")
STAGES = ("E0", "E1", "E2", "E3", "E4", "E5")
ROUTES = {
    "vision": {
        "runtime": "tflite / MediaPipe / OpenCV per original checkpoint",
        "fixtures": "labelled real photographs; masks, keypoints, boxes or PSNR/SSIM",
    },
    "audio": {
        "runtime": "TFLM or publisher audio DSP + ONNX/TFLite streaming state",
        "fixtures": "voice/silence/noise positive/negative with rights and sample hashes",
    },
    "text": {
        "runtime": "fastText / original multilingual semantic embedding runtime",
        "fixtures": "independent multilingual language / semantic retrieval holdout",
    },
    "ocr": {
        "runtime": "Paddle original OCR detector/recognizer with exact decoding",
        "fixtures": "annotated document images, lines and character-level ground truth",
    },
    "generative": {
        "runtime": "approved tiny generator full model/tokenizer/context pack",
        "fixtures": "repeatable bounded generation, memory, refusals, text quality",
    },
    "sensor": {
        "runtime": "task-specific predictor with original sensor/tabular preprocessing",
        "fixtures": "timestamped holdout sensor/anomaly labels without data leakage",
    },
}
STEPS = {
    "E0": "SOURCE_LOCK_CHECKPOINT_PACK_RIGHTS_BEFORE_INFERENCE",
    "E1": "BUILD_SOURCE_COMPATIBLE_RUNTIME_WITH_REAL_POSITIVE_NEGATIVE_FIXTURES",
    "E2": "REPRODUCE_ORIGINAL_INFERENCE_AND_FIX_CURRENT_HOLD",
    "E3": "RUN_DIVERSE_HELD_OUT_QUALITY_AND_ARM64_READINESS_NOT_E4",
    "E4": "EXACT_PACK_LICENSE_AND_CONSUMER_INTEGRATION_GATES_NOT_E5",
    "E5": "REGRESSION_AND_RELEASE_EVIDENCE_PRESERVATION",
}


def classify(category):
    if category.startswith("vision-"): return "vision"
    if category == "ocr" or category.startswith("ocr-"): return "ocr"
    if category == "text-generation-experimental": return "generative"
    if category.startswith("text-"): return "text"
    if category.startswith("audio-") or category.startswith("speech-"): return "audio"
    if category.startswith("tabular-") or category.startswith("sensor-"): return "sensor"
    raise ValueError("FASTTRACK50_UNROUTABLE_CATEGORY: " + repr(category))


def make(registry, lock):
    # Reuse the pre-existing validated 52-model freeze and 4.9 stage rules.
    evidence = build(registry, lock)
    models = {row["id"]: row for row in evidence["models"]}
    lanes = []
    assigned = set()
    for lane in LANES:
        items = []
        for raw in registry["models"]:
            if classify(raw["category"]) != lane: continue
            ident = raw["id"]
            if ident in assigned: raise ValueError("FASTTRACK50_DUPLICATE_MODEL: " + ident)
            assigned.add(ident)
            row = models[ident]
            items.append({
                "id": ident,
                "category": raw["category"],
                "stage": row["stage"],
                "status": row["status"],
                "source_pinned": row["source_pinned"],
                "pack_under_limit_verified": row["pack_under_limit_verified"],
                "android_device_tested": row["android_device_tested"],
                "commercial_rights_approved": row["commercial_rights_approved"],
                "next_gate": STEPS[row["stage"]],
                "blockers": row["gaps"],
            })
        if not items: raise ValueError("FASTTRACK50_EMPTY_FUNCTIONAL_LANE: " + lane)
        counts = Counter(item["stage"] for item in items)
        lanes.append({
            "lane": lane,
            "model_count": len(items),
            "counts": {stage: counts[stage] for stage in STAGES},
            "runtime": ROUTES[lane]["runtime"],
            "fixtures": ROUTES[lane]["fixtures"],
            "models": items,
        })
    if assigned != set(models) or len(assigned) != 52:
        raise ValueError("FASTTRACK50_MISSING_OR_UNKNOWN_ID: " + repr(sorted(set(models) ^ assigned)))
    if sum(a["model_count"] for a in lanes) != 52:
        raise ValueError("FASTTRACK50_COHORT_COUNT_DRIFT")
    return {
        "schema_version": 1,
        "wave": "fasttrack50-functional-parallel",
        "upstream_cohort": evidence["cohort"],
        "factory_baseline": lock["factory_baseline"],
        "catalog_total": evidence["total"],
        "counts": evidence["counts"],
        "functional_lanes": list(LANES),
        "cross_cutting_release_gate": {
            "stage": "release",
            "model_count": evidence["total"],
            "policy": "always-on exact source, SHA, complete pack <10000000 B, commercial rights, real ARM64 E4, consumer E5, no synthetic promotions",
        },
        "lanes": lanes,
    }


def audit_lane(report, lane):
    rows = next(g["models"] for g in report["lanes"] if g["lane"] == lane)
    if not rows: raise AssertionError("empty lane " + lane)
    for row in rows:
        stage = row["stage"]
        if stage in ("E1", "E2", "E3", "E4", "E5") and not row["source_pinned"]:
            raise AssertionError(row["id"] + ": unpinned source")
        if stage in ("E3", "E4", "E5") and not row["pack_under_limit_verified"]:
            raise AssertionError(row["id"] + ": unverified full pack")
        if stage in ("E4", "E5") and not row["android_device_tested"]:
            raise AssertionError(row["id"] + ": missing Android physical device")
        if stage == "E5" and not row["commercial_rights_approved"]:
            raise AssertionError(row["id"] + ": missing rights")
        if stage == "E0" and row["next_gate"] != STEPS["E0"]:
            raise AssertionError("E0 needs source/pack proof before execution")
    print(json.dumps({"lane": lane, "checked": len(rows),
                      "counts": next(g["counts"] for g in report["lanes"] if g["lane"] == lane),
                      "result": "FASTTRACK50_FUNCTIONAL_LANE_PASS"}, sort_keys=True))
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--lane", choices=LANES)
    args = parser.parse_args()
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    report = make(registry, lock)
    if args.lane:
        audit_lane(report, args.lane)
    if args.write:
        REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.check:
        if not REPORT.is_file() or json.loads(REPORT.read_text(encoding="utf-8")) != report:
            raise SystemExit("FASTTRACK50_FUNCTIONAL_MATRIX_DRIFT: regenerate deterministic report")
        for lane in LANES:
            audit_lane(report, lane)
        check_lane(build(registry, lock), "release")
    print(json.dumps({"cohort": report["catalog_total"], "counts": report["counts"],
                      "functional_lanes": len(report["lanes"]),
                      "result": "FASTTRACK50_ROUTING_VERIFIED"}, sort_keys=True))


if __name__ == "__main__":
    main()

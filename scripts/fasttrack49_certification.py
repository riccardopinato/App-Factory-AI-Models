#!/usr/bin/env python3
"""Fast Track IA 4.9: deterministic evidence-gap audit of EXACTLY the frozen 52 IDs.

This does not execute new inference or manufacture Android evidence. The checked
matrix records what is already proven and which independent gates remain.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from scripts.validate_registry import ROOT, MAX_BYTES, validate

REGISTRY = ROOT / "registry" / "MODELS.json"
LOCK = ROOT / "registry" / "FASTTRACK49_COHORT_LOCK.json"
MATRIX = ROOT / "reports" / "FASTTRACK49_CERTIFICATION_MATRIX.json"
STAGES = ("E0", "E1", "E2", "E3", "E4", "E5")
LANES = ("quality", "source", "candidate", "release")


def pinned(row):
    return bool(re.fullmatch(r"[a-f0-9]{64}", str(row.get("source_sha256", "")))
                or re.fullmatch(r"[a-f0-9]{40}", str(row.get("source_commit", ""))))


def rights_clear(row):
    approval = row.get("commercial_rights") or {}
    return bool(approval.get("review_status") == "approved_for_recorded_scope"
                and row.get("pack_sha256") is not None
                and approval.get("approved_pack_sha256") == row.get("pack_sha256"))


def next_quality_test(row):
    kind = row.get("category", "")
    if "ocr" in kind: return "labelled_multidocument_OCR_accuracy_and_layout"
    if "audio" in kind or "speech" in kind: return "diverse_real_audio_with_positive_negative_false_accept_reject"
    if "pose" in kind: return "independent_human_keypoint_annotations_and_error"
    if "super-resolution" in kind: return "multi_image_PSNR_SSIM_artifacts_and_runtime"
    if "face" in kind: return "consented_diverse_face_data_and_false_positive_rate"
    if "embedding" in kind or "text" in kind: return "held_out_multilingual_or_retrieval_accuracy"
    return "independent_representative_positive_negative_quality_benchmark"


WAKE_IDS = ("TAI-029", "TAI-030", "TAI-031", "TAI-032")


def wake_functional_verified(row):
    """No E3 from a proxy spectrogram, source lookup, or first frame alone."""
    data = row.get("frontend_exact_test") or {}
    proof = row.get("certification_evidence") or {}
    return bool(
        data.get("frontend") == "pymicro-features==2.0.2"
        and data.get("state_retained") is True
        and data.get("positive_total") == 3
        and data.get("positive_pass", 0) >= 2
        and data.get("negative_total") == 3
        and data.get("negative_pass") == 3
        and proof.get("run_url") == data.get("run_url")
    )


def record(row):
    grade = row["evidence_level"]
    size = row.get("pack_verified_bytes")
    has_pack = type(size) is int and 0 <= size < MAX_BYTES and bool(row.get("pack_sha256"))
    source_pinned = pinned(row)
    inference = row.get("inference_tested") is True
    device = row.get("device_tested") is True
    consumer = row.get("consumer_integrated") is True
    approved = rights_clear(row)
    gaps = []
    if not source_pinned: gaps.append("pin_exact_checkpoint_and_source_hash")
    if not has_pack: gaps.append("verify_complete_pack_under_10000000_bytes")
    if grade == "E0":
        gaps.append("execute_original_source_functional_inference")
    elif grade in ("E1", "E2"):
        gaps.append("execute_real_positive_negative_inference_for_E3")
    elif grade in ("E3", "E4", "E5"):
        gaps.append(next_quality_test(row))
    if not device: gaps.append("real_ARM64_Android_device_benchmark")
    if not approved: gaps.append("exact_pack_commercial_rights_review")
    if not consumer: gaps.append("consumer_app_integration_and_evidence")
    if grade == "E3": lane = "quality"
    elif grade in ("E1", "E2"): lane = "source"
    else: lane = "candidate"
    return {
        "id": row["id"], "name": row["name"], "stage": grade,
        "status": row.get("catalog_status", "candidate"), "lane": lane,
        "source_pinned": source_pinned, "pack_under_limit_verified": has_pack,
        "pack_bytes": size if has_pack else None, "linux_inference_observed": inference,
        "android_device_tested": device, "commercial_rights_approved": approved,
        "consumer_integrated": consumer,
        "wake_original_frontend_e3_verified": wake_functional_verified(row) if row["id"] in WAKE_IDS else None,
        "gaps": gaps,
    }


def build(registry, lock):
    models = registry["models"]
    ids = [row["id"] for row in models]
    required = lock["ids"]
    if len(set(required)) != len(required) or ids != required or len(ids) != 52:
        raise ValueError("FASTTRACK49_COHORT_DRIFT: admission of new/deleted/reordered IDs blocked")
    if lock["cohort"] != "fasttrack49-existing-52":
        raise ValueError("invalid cohort identity")
    errors = validate(registry)
    if errors:
        raise ValueError("REGISTRY_INVALID: " + "; ".join(errors))
    rows = [record(row) for row in models]
    counts = Counter(row["stage"] for row in rows)
    return {
        "schema_version": 1, "cohort": lock["cohort"],
        "factory_baseline": lock["factory_baseline"],
        "tinyai_baseline": lock["tinyai_baseline"],
        "total": len(rows),
        "counts": {grade: counts[grade] for grade in STAGES},
        "real_android_E4": sum(row["stage"] in ("E4", "E5") for row in rows),
        "commercial_release_approved": sum(row["commercial_rights_approved"] for row in rows),
        "models": rows,
    }


def check_lane(report, lane):
    models = report["models"]
    subset = models if lane == "release" else [row for row in models if row["lane"] == lane]
    if not subset:
        raise AssertionError("empty certification audit lane")
    for row in subset:
        grade = row["stage"]
        if grade in ("E1", "E2", "E3", "E4", "E5") and not row["source_pinned"]:
            raise AssertionError(row["id"] + ": source pin missing")
        if grade in ("E3", "E4", "E5") and not (row["pack_under_limit_verified"] and row["linux_inference_observed"]):
            raise AssertionError(row["id"] + ": cannot claim E3 with missing pack/inference")
        if row["id"] in WAKE_IDS and grade in ("E3", "E4", "E5") and not row["wake_original_frontend_e3_verified"]:
            raise AssertionError(row["id"] + ": wakeword E3 requires original frontend/state and pinned positive/negative semantic evidence")
        if grade in ("E4", "E5") and not row["android_device_tested"]:
            raise AssertionError(row["id"] + ": cannot claim E4 without real device evidence")
        if grade == "E5" and not row["consumer_integrated"]:
            raise AssertionError(row["id"] + ": cannot claim E5 without deployed consumer")
        if row["consumer_integrated"] and not row["commercial_rights_approved"]:
            raise AssertionError(row["id"] + ": no consumer adoption without exact-pack rights")
        if not row["commercial_rights_approved"] and "exact_pack_commercial_rights_review" not in row["gaps"]:
            raise AssertionError(row["id"] + ": rights gap hidden")
        if row["stage"] == "E3" and not any(g in row["gaps"] for g in
                ("labelled_multidocument_OCR_accuracy_and_layout",
                 "diverse_real_audio_with_positive_negative_false_accept_reject",
                 "independent_human_keypoint_annotations_and_error",
                 "multi_image_PSNR_SSIM_artifacts_and_runtime",
                 "consented_diverse_face_data_and_false_positive_rate",
                 "held_out_multilingual_or_retrieval_accuracy",
                 "independent_representative_positive_negative_quality_benchmark")):
            raise AssertionError(row["id"] + ": quality benchmark not scheduled")
    return len(subset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--lane", choices=LANES)
    args = parser.parse_args()
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    report = build(registry, lock)
    if args.check and json.loads(MATRIX.read_text(encoding="utf-8")) != report:
        raise SystemExit("FASTTRACK49_MATRIX_DRIFT: regenerate from frozen registry")
    if args.write:
        MATRIX.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n = check_lane(report, args.lane) if args.lane else sum(check_lane(report, l) for l in LANES[:3])
    print(json.dumps({"result": "FASTTRACK49_GATE_AUDIT_PASS", "total": report["total"],
                      "lane": args.lane or "all_nonoverlapping", "checked": n,
                      "counts": report["counts"],
                      "e4": report["real_android_E4"],
                      "approved_licenses": report["commercial_release_approved"]}, sort_keys=True))


if __name__ == "__main__":
    main()

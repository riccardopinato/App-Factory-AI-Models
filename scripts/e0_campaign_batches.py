#!/usr/bin/env python3
"""Fail-closed, 2 x 10 TinyAI E0 evidence intake. A report is NOT an E3 certificate.

The 20 IDs are frozen for this campaign. State may progress E0->E1->E2->E3,
but missing source, complete pack or direct runtime proof can never be inferred
from similar models or a successful *audit* workflow.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COHORT = (
    "TAI-003", "TAI-005", "TAI-006", "TAI-007", "TAI-009",
    "TAI-010", "TAI-011", "TAI-014", "TAI-020", "TAI-022",
    "TAI-024", "TAI-028", "TAI-038", "TAI-039", "TAI-040",
    "TAI-042", "TAI-044", "TAI-049", "TAI-050", "TAI-051",
)
# These are exact missing gates, not automatic evidence or inferred licenses.
NEXT_GATE = {
    "TAI-003": "Pin actual MobileNetV3 classifier INT8, then original image/negative inference",
    "TAI-005": "Specify a distinct Face Detection checkpoint and complete postprocessing; TAI-035 is not this ID",
    "TAI-006": "Select an exact wake-word model distinct from children TAI-029..032",
    "TAI-007": "Pin genuine YAMNet INT8 checkpoint and representative labeled audio",
    "TAI-009": "Prove complete OCR detector+recognizer+dictionary <10MB and end-to-end text accuracy",
    "TAI-010": "Verify YOLO11n INT8 bytes, AGPL/Enterprise constraints and labeled mAP",
    "TAI-011": "Identify independent checkpoint; TAI-016/017 already represent the two variants",
    "TAI-014": "Verify YOLOv8n INT8 pack, license and independent detection mAP",
    "TAI-020": "Improve held-out anomaly recall beyond 0.85 without changing test-set threshold",
    "TAI-022": "Acquire consented, labeled, device-relevant fall and non-fall safety corpus",
    "TAI-024": "Find a complete multilingual translation model; SentencePiece alone is tokenizer",
    "TAI-028": "Identify recognizer distinct from English TAI-037, with real labeled transcription",
    "TAI-038": "Compile original RNNoise engine and verify full model+DSP pack on clean/noisy speech",
    "TAI-039": "Fix DTLN DSP and independently show positive SI-SDR on representative pairs",
    "TAI-040": "Pin exact compact DeepFilterNet checkpoint, DSP and complete pack size",
    "TAI-042": "Pin Piper x_low voice ONNX+JSON, required phonemizer and complete <10MB assets",
    "TAI-044": "Obtain actual DeepLabV3 MobileNetV2 INT8 and labeled segmentation IoU",
    "TAI-049": "Identify exact MobileFaceNet INT8 and independent non-leaking face pairs",
    "TAI-050": "Pin Lyra encoder+decoder complete package and real speech round-trip quality",
    "TAI-051": "Pin ultra-light EnCodec package and real audio encode/decode quality",
}
assert set(COHORT) == set(NEXT_GATE) and len(COHORT) == len(set(COHORT)) == 20
MAX_BYTES = 10_000_000


def evaluate(item):
    mid = item["id"]
    level = item.get("evidence_level")
    source_ok = bool(
        item.get("source_commit") or
        (item.get("source_type") == "publisher_sha256" and item.get("source_sha256"))
    ) and bool(item.get("source_assets"))
    size = item.get("pack_verified_bytes")
    pack_ok = (
        type(size) is int and 0 < size < MAX_BYTES and
        isinstance(item.get("pack_sha256"), str) and
        len(item["pack_sha256"]) == 64 and
        all(c in "0123456789abcdef" for c in item["pack_sha256"])
    )
    proof = item.get("certification_evidence") or {}
    direct_ok = bool(
        item.get("inference_tested") and item.get("test_evidence_url") and
        proof.get("source_pr_head_sha") and proof.get("run_url") and
        item.get("certification_scope") and item.get("certification_limits")
    )
    # A model's E3 must satisfy all three *recorded* gates; actual CI checks
    # remain authoritative and cannot be substituted by this offline report.
    if level in ("E3", "E4", "E5") and not (source_ok and pack_ok and direct_ok):
        raise ValueError(f"{mid}: claimed {level} without recorded E3 evidence")
    return {
        "id": mid,
        "name": item["name"],
        "level": level,
        "status": item.get("catalog_status"),
        "pinned_source_recorded": source_ok,
        "complete_pack_under_10mb_recorded": pack_ok,
        "exact_source_runtime_proof_recorded": direct_ok,
        "source_url": item.get("source_url"),
        "next_gate": None if level in ("E3", "E4", "E5") else NEXT_GATE[mid],
        "disposition": "E3_RECORDED_SCOPE_ONLY" if level in ("E3", "E4", "E5") else "HOLD_E3_NOT_PROVEN",
    }


def build(data, batch):
    models = {x["id"]: x for x in data["models"]}
    if len(models) != len(data["models"]):
        raise ValueError("Duplicate IDs in canonical registry")
    missing = set(COHORT) - set(models)
    if missing:
        raise ValueError("Campaign IDs missing from canonical registry: " + repr(sorted(missing)))
    ids = COHORT[(batch - 1) * 10: batch * 10]
    records = [evaluate(models[mid]) for mid in ids]
    return {
        "schema_version": 1,
        "campaign": "fasttrack59-e0-cohort20",
        "batch": batch,
        "baseline_total_ids": len(COHORT),
        "model_registry_sha256": hashlib.sha256(
            json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "counts": {
            "records": len(records),
            "E3_or_higher_recorded": sum(x["disposition"] == "E3_RECORDED_SCOPE_ONLY" for x in records),
            "not_yet_E3": sum(x["disposition"] == "HOLD_E3_NOT_PROVEN" for x in records),
        },
        "note": "Mechanical evidence audit only. PASS does not certify models or actual inference. E3 requires separate exact-source green CI.",
        "models": records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True, type=int, choices=(1, 2))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.loads((ROOT / "registry" / "MODELS.json").read_text(encoding="utf-8"))
    report = build(data, args.batch)
    output = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

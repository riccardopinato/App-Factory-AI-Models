#!/usr/bin/env python3
"""Offline catalog gate: no network or dynamic dependencies."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_LEVELS = {"E0", "E1", "E2", "E3", "E4", "E5"}
MAX_BYTES = 10_000_000


def validate(data):
    errors = []
    if data.get("schema_version") != 1 or data.get("byte_limit_exclusive") != MAX_BYTES:
        errors.append("invalid schema_version or byte limit")
    models = data.get("models")
    if not isinstance(models, list) or not models:
        return ["models must be a non-empty list"]
    ids = set()
    for i, item in enumerate(models):
        if not isinstance(item, dict):
            errors.append(f"models[{i}] is not an object")
            continue
        mid = item.get("id")
        if not isinstance(mid, str) or not re.fullmatch(r"TAI-\d{3}", mid):
            errors.append(f"models[{i}] has invalid id")
            continue
        if mid in ids:
            errors.append(f"duplicate id {mid}")
        ids.add(mid)
        if not str(item.get("source_url", "")).startswith("https://"):
            errors.append(f"{mid}: source_url must use https")
        lvl = item.get("evidence_level")
        if lvl not in ALLOWED_LEVELS:
            errors.append(f"{mid}: invalid evidence level")
        sz = item.get("pack_verified_bytes")
        if sz is not None and (type(sz) is not int or sz < 0 or sz >= MAX_BYTES):
            errors.append(f"{mid}: verified pack bytes must be integer < 10000000")
        if sz is not None and not re.fullmatch(r"[a-f0-9]{64}", str(item.get("pack_sha256", ""))):
            errors.append(f"{mid}: verified pack requires SHA-256")
        if lvl in {"E1", "E2", "E3", "E4", "E5"}:
            publisher_pinned = item.get("source_type") == "publisher_sha256"
            hf_revision_pinned = item.get("source_type") == "hf_revision_sha"
            if publisher_pinned:
                if not str(item.get("source_artifact_url", "")).startswith("https://"):
                    errors.append(f"{mid}: invalid publisher URL")
                if not re.fullmatch(r"[a-f0-9]{64}", str(item.get("source_sha256", ""))):
                    errors.append(f"{mid}: publisher source must be pinned by SHA-256")
            elif not re.fullmatch(r"[a-f0-9]{40}", str(item.get("source_commit", ""))):
                errors.append(f"{mid}: E1+ requires pinned upstream commit or publisher SHA-256")
            assets = item.get("source_assets")
            if not isinstance(assets, list) or not assets:
                errors.append(f"{mid}: E1+ requires source assets")
            else:
                for a in assets:
                    if publisher_pinned or hf_revision_pinned:
                        if not re.fullmatch(r"[a-f0-9]{64}", str(a.get("sha256", ""))):
                            errors.append(f"{mid}: publisher source asset missing SHA-256")
                    elif not re.fullmatch(r"[a-f0-9]{40}", str(a.get("git_blob_sha", ""))):
                        errors.append(f"{mid}: Git source asset missing blob SHA")
                    if type(a.get("bytes")) is not int or a["bytes"] < 1:
                        errors.append(f"{mid}: invalid source asset length")
        if item.get("source_type") == "hf_revision_sha" and not re.fullmatch(r"[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+", str(item.get("source_repo", ""))):
            errors.append(f"{mid}: invalid pinned Hugging Face repository")
        if item.get("source_bytes_verified"):
            assets = item.get("source_assets") or []
            if not assets or not all(re.fullmatch(r"[a-f0-9]{64}", str(a.get("sha256", ""))) for a in assets):
                errors.append(f"{mid}: source-verified asset requires SHA-256 for each file")
            if sum(a.get("bytes", 0) for a in assets) != item.get("source_total_bytes"):
                errors.append(f"{mid}: verified source size mismatch")
            if sum(a.get("bytes", 0) for a in assets) >= MAX_BYTES:
                errors.append(f"{mid}: source asset total exceeds threshold")
            if not str(item.get("source_ci_run", "")).startswith("https://github.com/"):
                errors.append(f"{mid}: missing source CI evidence")
        if lvl in {"E2", "E3", "E4", "E5"} and not item.get("upstream_test_path"):
            errors.append(f"{mid}: E2+ requires identified upstream test")
        if lvl in {"E3", "E4", "E5"}:
            if not item.get("certification_scope") or not item.get("certification_limits"):
                errors.append(f"{mid}: E3+ needs exact tested scope and limitations")
            proof = item.get("certification_evidence") or {}
            if not re.fullmatch(r"[a-f0-9]{40}", str(proof.get("source_pr_head_sha", ""))):
                errors.append(f"{mid}: E3+ needs source-head evidence")
            if not str(proof.get("run_url", "")).startswith("https://github.com/"):
                errors.append(f"{mid}: E3+ needs exact CI run evidence")
            if not item.get("inference_tested") or sz is None or not item.get("test_evidence_url"):
                errors.append(f"{mid}: E3+ requires verified pack and real inference evidence")
        if lvl in {"E4", "E5"} and not item.get("device_tested"):
            errors.append(f"{mid}: E4+ requires real device evidence")
        # Consumer deployment and production adoption are separate from E3 donor evidence.
        # This is a mandatory recorded-rights gate, NOT an automated legal opinion.
        production_use = item.get("consumer_integrated") is True or item.get("catalog_status") == "adopted" or lvl == "E5"
        if production_use:
            rights = item.get("commercial_rights") or {}
            if rights.get("review_status") != "approved_for_recorded_scope":
                errors.append(f"{mid}: consumer/adopted release requires explicit commercial model rights review")
            if rights.get("approved_pack_sha256") != item.get("pack_sha256") or sz is None:
                errors.append(f"{mid}: rights review must bind this exact verified model pack SHA-256")
            if not str(rights.get("license_evidence_url", "")).startswith("https://"):
                errors.append(f"{mid}: rights review needs official license provenance URL")
            if not str(rights.get("use_scope", "")).strip():
                errors.append(f"{mid}: rights review needs exact documented distribution/use scope")
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(rights.get("reviewed_at", ""))):
                errors.append(f"{mid}: rights review date must be YYYY-MM-DD")
            if not str(rights.get("reviewer_note", "")).strip():
                errors.append(f"{mid}: rights review requires documented human acknowledgment")
        if lvl == "E5" and not item.get("consumer_integrated"):
            errors.append(f"{mid}: E5 requires independent consumer evidence")
    return errors


def main():
    data = json.loads((ROOT / "registry" / "MODELS.json").read_text(encoding="utf-8"))
    errors = validate(data)
    if errors:
        print("\n".join(errors))
        raise SystemExit(1)
    print(f"CATALOG_PASS models={len(data['models'])} E1plus={sum(x['evidence_level'] != 'E0' for x in data['models'])} certified_E3plus={sum(x['evidence_level'] in {'E3', 'E4', 'E5'} for x in data['models'])}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compute evidence-aware GitHub Actions impact from exact git revisions.

Do NOT rerun unchanged model provenance/inference simply because README,
catalog-only E0 entries, or another independent model changed. Shared runtime
tools and a changed job body trigger conservative dependent retesting.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path
from scripts.validate_registry import ROOT

JOBS = {
    "pinned-source-check": {"TAI-013"},
    "fasttext-lid-discovery": {"TAI-001"},
    "fasttrack43-silero-onnx": {"TAI-002"},
    "fasttrack43-model2vec": {"TAI-004"},
    "fasttrack43-microwakeword-v2": {"TAI-029", "TAI-030"},
    "fasttrack43-wakeword-third-cohort": {"TAI-031", "TAI-032"},
    "fasttrack43-person-detector": {"TAI-033"},
    "fasttrack43-yamnet-official": {"TAI-034"},
    "fasttrack43-blazeface-official": {"TAI-035"},
    "fasttrack43-mobilenetv3-embedder-official": {"TAI-036"},
    "fasttrack43-mobilenetv2-quant": {"TAI-008"},
    "fasttrack44-hand-landmarker": {"TAI-015"},
    "fasttrack44-paddle-ocr": {"TAI-027", "TAI-037"},
    "fasttrack45-paddle-inference": {"TAI-027", "TAI-037"},
    "fasttrack46-paddle-ctc": {"TAI-037"},
    "fasttrack48-paddle-det-real": {"TAI-027"},
    "wave2-selfie-segmentation": {"TAI-043"},
    "wave2-movenet-discovery": {"TAI-047"},
    "wave2-rnnoise-source": {"TAI-038"},
    "wave3-real-pose": {"TAI-047"},
    "wave3-fsrcnn-real": {"TAI-045"},
    "wave3-espcn-real": {"TAI-046"},
    "fasttrack49-fsrcnn-quality": {"TAI-045"},
    "fasttrack49-espcn-quality": {"TAI-046"},
    "fasttrack49-hand-multiscene": {"TAI-015"},
    "fasttrack49-face-multiscene": {"TAI-035"},
    "fasttrack49-selfie-multiscene": {"TAI-043"},
    "fasttrack49-lid-robustness": {"TAI-001"},
    "fasttrack49-model2vec-multilingual": {"TAI-004"},
    "fasttrack49-native-speech": {"TAI-013"},
    "fasttrack49-native-person": {"TAI-033"},
    "fasttrack49-wake-nabu": {"TAI-029"},
    "fasttrack49-wake-vad": {"TAI-030"},
    "fasttrack49-wake-jarvis": {"TAI-031"},
    "fasttrack49-wake-mycroft": {"TAI-032"},
    "fasttrack49-exact-nabu": {"TAI-029"},
    "fasttrack49-exact-vad": {"TAI-030"},
    "fasttrack49-exact-jarvis": {"TAI-031"},
    "fasttrack49-exact-mycroft": {"TAI-032"},
}
CODE_DEPENDENCIES = {
    "pinned-source-check": {"scripts/fetch_source_pack.py"},
    "fasttext-lid-discovery": {"scripts/fasttext_lid_smoke.py"},
    "fasttrack43-silero-onnx": {"scripts/silero_vad_probe.py"},
    "fasttrack43-model2vec": {"scripts/model2vec_probe.py"},
    "fasttrack43-microwakeword-v2": {"scripts/microwakeword_probe.py"},
    "fasttrack43-wakeword-third-cohort": {"scripts/microwakeword_probe.py"},
    "fasttrack43-person-detector": {"scripts/vision_person_probe.py"},
    "fasttrack43-yamnet-official": {"scripts/official_tflite_probe.py"},
    "fasttrack43-blazeface-official": {"scripts/official_tflite_probe.py"},
    "fasttrack43-mobilenetv3-embedder-official": {"scripts/official_tflite_probe.py"},
    "fasttrack43-mobilenetv2-quant": {"scripts/mobilenetv2_quant_probe.py"},
    "fasttrack44-hand-landmarker": {"scripts/hand_landmarker_probe.py"},
    "fasttrack44-paddle-ocr": {"scripts/paddle_ocr_pack_probe.py"},
    "fasttrack45-paddle-inference": {"scripts/paddle_ocr_cpu_infer.py"},
    "fasttrack46-paddle-ctc": {"scripts/paddle_ctc_decode_probe.py"},
    "fasttrack48-paddle-det-real": {"scripts/paddle_db_detector_real_probe.py"},
    "wave2-selfie-segmentation": {"scripts/selfie_segmentation_real_probe.py"},
    "wave2-movenet-discovery": {"scripts/movenet_source_probe.py"},
    "wave2-rnnoise-source": {"scripts/rnnoise_source_discovery.py"},
    "wave3-real-pose": {"scripts/movenet_real_pose_probe.py"},
    "wave3-fsrcnn-real": {"scripts/superres_real_image_probe.py"},
    "wave3-espcn-real": {"scripts/superres_real_image_probe.py"},
    "fasttrack49-fsrcnn-quality": {"scripts/fasttrack49_superres_quality.py"},
    "fasttrack49-espcn-quality": {"scripts/fasttrack49_superres_quality.py"},
    "fasttrack49-hand-multiscene": {"scripts/fasttrack49_mediapipe_multiscene.py"},
    "fasttrack49-face-multiscene": {"scripts/fasttrack49_mediapipe_multiscene.py"},
    "fasttrack49-selfie-multiscene": {"scripts/fasttrack49_mediapipe_multiscene.py"},
    "fasttrack49-lid-robustness": {"scripts/fasttrack49_lid_robustness.py"},
    "fasttrack49-model2vec-multilingual": {"scripts/fasttrack49_model2vec_multilingual.py"},
    "fasttrack49-native-speech": {"scripts/fasttrack49_tflm_native_upstream.py"},
    "fasttrack49-native-person": {"scripts/fasttrack49_tflm_native_upstream.py"},
    "fasttrack49-wake-nabu": {"scripts/fasttrack49_wake_real_audio_diagnostic.py"},
    "fasttrack49-wake-vad": {"scripts/fasttrack49_wake_real_audio_diagnostic.py"},
    "fasttrack49-wake-jarvis": {"scripts/fasttrack49_wake_real_audio_diagnostic.py"},
    "fasttrack49-wake-mycroft": {"scripts/fasttrack49_wake_real_audio_diagnostic.py"},
    "fasttrack49-exact-nabu": {"scripts/fasttrack49_wake_original_frontend.py"},
    "fasttrack49-exact-vad": {"scripts/fasttrack49_wake_original_frontend.py"},
    "fasttrack49-exact-jarvis": {"scripts/fasttrack49_wake_original_frontend.py"},
    "fasttrack49-exact-mycroft": {"scripts/fasttrack49_wake_original_frontend.py"},
}
GLOBAL_SOURCE_DEPENDENCIES = {"scripts/pack_store.py", "scripts/fetch_source_pack.py"}
CRITICAL_MODEL_FIELDS = {
    "source_repo", "source_commit", "source_assets", "source_type",
    "source_artifact_url", "source_sha256", "source_total_bytes",
    "pack_sha256", "pack_verified_bytes", "license_status",
}

def git_show(commit, path):
    try:
        return subprocess.check_output(["git", "show", f"{commit}:{path}"],
                                       cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        return None

def changed_paths(base, head):
    raw = subprocess.check_output(["git", "diff", "--name-only", base, head],
                                  cwd=ROOT, text=True)
    return set(raw.splitlines())

def split_jobs(text):
    if not text:
        return {}
    # Github Actions jobs start at exactly two spaces; do not mistake steps
    # or matrix expressions for separate jobs.
    sections = re.split(r"(?m)^(?=  [a-z][a-z0-9-]*:\s*$)", text)
    found = {}
    for part in sections:
        m = re.match(r"^  ([a-z][a-z0-9-]*):" + chr(10), part)
        if not m:
            continue
        cleaned = re.sub(r"(?m)^    (?:needs: impact|if: needs\.impact\.outputs\.[^\n]+)\n", "", part)
        found[m.group(1)] = cleaned.rstrip()
    return found

def record_changes(before, after):
    old = {m["id"]: m for m in (before or {}).get("models", [])}
    new = {m["id"]: m for m in (after or {}).get("models", [])}
    changed = set()
    for mid in old.keys() | new.keys():
        a, b = old.get(mid), new.get(mid)
        if a is None or b is None:
            changed.add(mid)
        elif any(a.get(f) != b.get(f) for f in CRITICAL_MODEL_FIELDS):
            changed.add(mid)
    return changed

def calculate(paths, before, after, before_workflow, after_workflow,
              existing_impact_script=True, force=False):
    a = split_jobs(before_workflow)
    b = split_jobs(after_workflow)
    source_ids = record_changes(before, after)
    # The impact router itself is covered by the always-on unit suite.
    # Updating only model-to-job mappings is NOT permission to replay already
    # certified unrelated inference tasks. Shared runtime/pack changes still
    # cause conservative full model rechecks.
    all_jobs = force or bool(paths & GLOBAL_SOURCE_DEPENDENCIES)
    impact = {}
    for job, ids in JOBS.items():
        # A workflow job changed: retest only that model job, never every model.
        modified_job = a.get(job) != b.get(job)
        relevant_code = bool(paths & CODE_DEPENDENCIES.get(job, set()))
        impact[job] = bool(
            all_jobs or modified_job or relevant_code or (source_ids & ids))
    return impact, sorted(source_ids)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--github-output", default="")
    parser.add_argument("--force-all", action="store_true")
    args = parser.parse_args()
    paths = changed_paths(args.base, args.head)
    before_json = git_show(args.base, "registry/MODELS.json")
    current_json = (ROOT / "registry" / "MODELS.json").read_text(encoding="utf-8")
    before_wf = git_show(args.base, ".github/workflows/tinyai-ci.yml")
    after_wf = (ROOT / ".github" / "workflows" / "tinyai-ci.yml").read_text(encoding="utf-8")
    impact, source_ids = calculate(paths, json.loads(before_json) if before_json else None,
                                   json.loads(current_json), before_wf, after_wf,
                                   existing_impact_script=git_show(args.base, "scripts/ci_impact.py") is not None,
                                   force=args.force_all)
    output = {"run_" + job.replace("-", "_"): "true" if run else "false"
              for job, run in impact.items()}
    if args.github_output:
        with Path(args.github_output).open("a", encoding="utf-8") as f:
            for name, value in output.items():
                f.write(f"{name}={value}\n")
    print(json.dumps({"changed_models":source_ids, "changed_files":sorted(paths),
                      "decisions":impact, "rerun_jobs":sorted(job for job, yes in impact.items() if yes)},
                     sort_keys=True))
if __name__ == "__main__":
    main()

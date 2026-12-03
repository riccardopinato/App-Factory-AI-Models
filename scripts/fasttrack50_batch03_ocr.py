#!/usr/bin/env python3
"""FastTrack 5.0 — PINNED English PP-OCRv4 recognizer actual CTC on extra texts."""
import hashlib
import json
import tempfile
from pathlib import Path
from scripts.paddle_ocr_cpu_infer import read_verified_model, guarded_extract
from scripts.paddle_ctc_decode_probe import ctc_greedy, normalize, prepare
from scripts.validate_registry import ROOT

SAMPLES = ("ANNA", "DIARY", "2026", "CLEANER", "FLOWER", "ITALY")


def summarize(rows):
    by_font = {font: {"correct": sum(x["matches"] for x in rows if x["font"] == font),
                      "total": sum(x["font"] == font for x in rows)}
               for font in ("default", "medium", "large")}
    return {"total": len(rows), "exact_normalized": sum(x["matches"] for x in rows),
            "by_font": by_font}


def run():
    import numpy as np
    import paddle
    tar, members, dictionary = read_verified_model("TAI-037")
    entry = next(m for m in json.loads((ROOT / "registry/MODELS.json").read_text())["models"]
                 if m["id"] == "TAI-037")
    digest = hashlib.sha256()
    for asset in entry["source_assets"]:
        digest.update(asset["path"].encode() + b"\x00" + str(asset["bytes"]).encode() +
                      b"\x00" + bytes.fromhex(asset["sha256"]))
    if digest.hexdigest() != entry["pack_sha256"] or dictionary is None:
        raise ValueError("unverified OCR publisher source or dictionary")
    vocab = dictionary.decode("utf-8").splitlines()
    with tempfile.TemporaryDirectory(prefix="tinyai-batch03-ctc-") as directory:
        model, params = guarded_extract(tar, members, directory)
        config = paddle.inference.Config(str(model), str(params))
        config.disable_gpu()
        config.enable_new_ir(True)
        config.switch_ir_optim(False)
        config.disable_glog_info()
        config.set_cpu_math_library_num_threads(1)
        predictor = paddle.inference.create_predictor(config)
        if len(predictor.get_input_names()) != 1 or len(predictor.get_output_names()) != 1:
            raise ValueError("changed publisher OCR tensor interface")
        inp = predictor.get_input_handle(predictor.get_input_names()[0])
        out = predictor.get_output_handle(predictor.get_output_names()[0])
        rows = []
        for font in ("default", "medium", "large"):
            for expected in SAMPLES:
                image = prepare(expected, font)
                inp.reshape(image.shape)
                inp.copy_from_cpu(image)
                predictor.run()
                scores = np.asarray(out.copy_to_cpu())
                if not scores.size or not np.isfinite(scores).all():
                    raise ValueError("invalid original OCR CTC output")
                predicted = ctc_greedy(scores, vocab)
                rows.append({"font": font, "expected": expected, "predicted": predicted,
                             "matches": normalize(expected) == normalize(predicted)})
    return {"experiment": "FASTTRACK50_OCR_CTC_BATCH03", "model_id": "TAI-037",
            "source_pack_sha256": entry["pack_sha256"],
            "rows": rows, "summary": summarize(rows),
            "evidence_level_unchanged": "E3", "android_tested": False,
            "commercial_release_approved": False,
            "limits": "18 synthetic rendered English word/number images, no photographed documents, Italian diacritics or mobile performance; no grade promotion"}


def main():
    report = run()
    output = Path("build/fasttrack50-batch03-ocr.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"experiment": report["experiment"], "summary": report["summary"],
                      "candidate_promotion": False}, sort_keys=True))


if __name__ == "__main__":
    main()

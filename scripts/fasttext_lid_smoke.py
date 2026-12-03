#!/usr/bin/env python3
"""Real fastText LID source + inference experiment, Linux/Python scope only.

Explicit exploratory mode does NOT certify provenance; once SHA-256 is recorded,
CI must pass the --expected-sha256 option to fail closed on upstream changes.
"""
import argparse
import hashlib
import json
import re
import tempfile
import urllib.request
from pathlib import Path

MODEL_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
MAX_BYTES = 10_000_000

CASES = (
    ("it", "Questa è una frase completa scritta in lingua italiana e contiene molte parole riconoscibili."),
    ("en", "This is a complete English sentence written to recognize which language the person is using."),
    ("es", "Esta es una oración completa escrita en español con varias palabras para identificar el idioma."),
    ("fr", "Cette phrase est entièrement rédigée en français afin de reconnaître correctement la langue utilisée."),
)


def download_model(expected_sha256=None):
    if expected_sha256 and not re.fullmatch(r"[a-f0-9]{64}", expected_sha256):
        raise ValueError("invalid expected sha256")
    with urllib.request.urlopen(MODEL_URL, timeout=40) as response:
        payload = response.read(MAX_BYTES + 1)
    if not payload or len(payload) >= MAX_BYTES:
        raise ValueError("model empty or violates strict pack size limit")
    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("official model changed: SHA-256 mismatch")
    return payload, digest


def evaluate(model_file):
    import fasttext  # optional test dependency, never automatically bundled with an app
    model = fasttext.load_model(str(model_file))
    results = []
    for expected, sentence in CASES:
        labels, scores = model.predict(sentence, k=1)
        detected = labels[0].removeprefix("__label__")
        results.append({"expected": expected, "detected": detected, "score": round(float(scores[0]), 5)})
    if any(v["expected"] != v["detected"] for v in results):
        raise ValueError("language classification regression")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha256", help="required for provenance-locked repeatable tests")
    parser.add_argument("--observe-unpinned", action="store_true", help="one-time source discovery only")
    args = parser.parse_args()
    if not args.expected_sha256 and not args.observe_unpinned:
        parser.error("provide a trusted SHA-256 or --observe-unpinned (not certification)")
    payload, digest = download_model(args.expected_sha256)
    print(json.dumps({"stage":"source_observed", "model_sha256":digest, "model_bytes":len(payload)}), flush=True)
    with tempfile.TemporaryDirectory(prefix="fasttext-lid-") as tmp:
        model_path = Path(tmp) / "lid.176.ftz"
        model_path.write_bytes(payload)
        results = evaluate(model_path)
    print(json.dumps({
        "result": "DISCOVERY_ONLY_UNPINNED" if args.observe_unpinned and not args.expected_sha256 else "PINNED_ARTIFACT_INFERENCE_PASS",
        "model_sha256": digest, "model_bytes": len(payload),
        "scope": "Linux Python fasttext-wheel runtime, not Flutter/Android",
        "test_cases": results,
        "commercial_redistribution": "HOLD: model CC-BY-SA-3.0 obligations",
    }, sort_keys=True))


if __name__ == "__main__":
    main()

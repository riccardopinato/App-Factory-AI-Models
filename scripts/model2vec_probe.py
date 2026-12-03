#!/usr/bin/env python3
"""Source-pinned Model2Vec static embeddings prototype with full-pack size gate.
This is English-centric. Similarity fixtures are not a multilingual QA benchmark.
"""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE_REPO = "minishlab/potion-base-2M"
SOURCE_REVISION = "0f8d201755d6bbc9b974d33755226cad733acc35"
REQUIRED = (
    "model.safetensors", "tokenizer.json", "config.json",
    "modules.json", "special_tokens_map.json", "tokenizer_config.json",
    "vocab.txt",
)
LIMIT = 10_000_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="build/model2vec")
    parser.add_argument("--expected-pack-sha256")
    parser.add_argument("--observe-unpinned", action="store_true")
    args = parser.parse_args()
    if not args.expected_pack_sha256 and not args.observe_unpinned:
        parser.error("trusted pack SHA or explicit discovery mode required")
    from huggingface_hub import snapshot_download
    from model2vec import StaticModel
    import numpy as np
    dest = Path(args.output)
    snapshot_download(repo_id=SOURCE_REPO, revision=SOURCE_REVISION, allow_patterns=list(REQUIRED), local_dir=str(dest))
    report = {}
    total = 0
    digest = hashlib.sha256()
    for path in REQUIRED:
        f = dest / path
        if not f.is_file():
            raise ValueError("required model asset missing: "+path)
        blob = f.read_bytes()
        total += len(blob)
        sha = hashlib.sha256(blob).hexdigest()
        report[path] = {"size_bytes": len(blob), "sha256": sha}
        digest.update(path.encode("utf-8") + b"\x00" + str(len(blob)).encode("ascii") + b"\x00" + bytes.fromhex(sha))
    if total >= LIMIT:
        raise ValueError(f"full Model2Vec pack not under 10MB: {total}")
    pack_sha = digest.hexdigest()
    if args.expected_pack_sha256 and pack_sha != args.expected_pack_sha256:
        raise ValueError("immutable Model2Vec pack digest changed")
    # Produce a verified native pack manifest for the shared offline installer.
    from scripts.pack_store import read_manifest, verify_files
    manifest = {
        "pack_id": "tai-004", "version": SOURCE_REVISION,
        "assets": [{"path": p, "bytes": report[p]["size_bytes"], "sha256": report[p]["sha256"]}
                   for p in REQUIRED],
    }
    manifest_path = dest / "pack.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    verify_files(read_manifest(manifest_path), dest)
    model = StaticModel.from_pretrained(str(dest))
    phrases = [
        "A cat sleeps peacefully on the couch",
        "A kitten is resting on the sofa",
        "The train left the railway station",
        "Oggi ho annotato un appuntamento importante",
    ]
    embeddings = np.asarray(model.encode(phrases), dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] != 4 or embeddings.shape[1] < 16:
        raise ValueError("unexpected embeddings dimension")
    normalized = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8)
    similarity = normalized @ normalized.T
    positive, negative = float(similarity[0, 1]), float(similarity[0, 2])
    if not (positive > negative and np.isfinite(similarity).all()):
        raise ValueError("English semantic similarity fixture failed")
    print(json.dumps({
        "result": "PINNED_MODEL2VEC_INFERENCE_PASS" if args.expected_pack_sha256 else "SOURCE_PINNED_MODEL2VEC_DISCOVERY",
        "source_repo": SOURCE_REPO, "source_revision": SOURCE_REVISION,
        "pack_sha256": pack_sha, "pack_bytes": total,
        "assets": report, "embedding_dimension": embeddings.shape[1],
        "paraphrase_cosine": round(positive, 4), "unrelated_cosine": round(negative, 4),
        "italian_quality": "NOT_VERIFIED", "mobile_runtime": "NOT_TESTED",
        "license": "MIT model card; verify runtime/transitive dependencies",
        "tested_platform": "Linux Python"
    }, sort_keys=True))


if __name__ == "__main__":
    main()

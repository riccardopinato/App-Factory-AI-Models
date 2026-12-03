#!/usr/bin/env python3
"""TAI-025: genuinely train and export small fastText sentiment checkpoint.

The source is pinned NLTK movie_reviews; three stratified seed experiments,
no cross-split claims of independent corpora or automated E3 promotion.
"""
import hashlib
import io
import json
import pathlib
import tempfile
import zipfile
from scripts.fasttrack50_real_campaigns import fetch, MOVIE_URL, MOVIE_SHA, MOVIE_REV
from scripts.validate_registry import MAX_BYTES


def load_reviews():
    raw = fetch(MOVIE_URL, 10_000_000)
    if hashlib.sha256(raw).hexdigest() != MOVIE_SHA:
        raise ValueError("movie_reviews source drift")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = sorted(n for n in z.namelist() if n.startswith("movie_reviews/")
                       and ("/pos/" in n or "/neg/" in n) and n.endswith(".txt"))
        if len(names) != 2000:
            raise ValueError("NLTK corpus sample-count changed")
        rows = [("__label__pos" if "/pos/" in n else "__label__neg",
                 z.read(n).decode("utf-8", errors="replace").replace("\n", " ").replace("\r", " "))
                for n in names]
    return rows


def run():
    import fasttext
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    rows = load_reviews()
    output = pathlib.Path("build/fasttrack51-sentiment")
    output.mkdir(parents=True, exist_ok=True)
    observed = []
    for seed in (17, 49, 71):
        train, test = train_test_split(rows, test_size=0.25, stratify=[x[0] for x in rows],
                                       random_state=seed)
        with tempfile.TemporaryDirectory() as work:
            source = pathlib.Path(work) / "train.txt"
            source.write_text("\n".join(f"{lab} {text}" for lab, text in train) + "\n",
                              encoding="utf-8")
            model = fasttext.train_supervised(input=str(source), lr=0.5, epoch=15,
                                              wordNgrams=2, dim=24, minCount=2,
                                              thread=1, verbose=0)
            model.quantize(input=str(source), qnorm=True, retrain=True,
                           cutoff=30000, dsub=2, verbose=0)
            checkpoint = pathlib.Path(work) / "sentiment.ftz"
            model.save_model(str(checkpoint))
            pack = checkpoint.read_bytes()
            if not 0 < len(pack) < MAX_BYTES:
                raise ValueError("complete compressed checkpoint exceeds size budget")
            predictions = [model.predict(s.replace("\n", " "))[0][0] for _, s in test]
            truth = [lab for lab, _ in test]
            obs = {"seed": seed, "train_rows": len(train), "holdout_rows": len(test),
                   "accuracy": round(float(accuracy_score(truth, predictions)), 6),
                   "f1_positive": round(float(f1_score(truth, predictions, pos_label="__label__pos")), 6),
                   "precision_positive": round(float(precision_score(truth, predictions, pos_label="__label__pos")), 6),
                   "recall_positive": round(float(recall_score(truth, predictions, pos_label="__label__pos")), 6),
                   "checkpoint_bytes": len(pack),
                   "checkpoint_sha256": hashlib.sha256(pack).hexdigest()}
            if seed == 49:
                (output / "sentiment-seed49.ftz").write_bytes(pack)
                loaded = fasttext.load_model(str(output / "sentiment-seed49.ftz"))
                if any(loaded.predict(s)[0][0] != predictions[i] for i, (_, s) in enumerate(test)):
                    raise ValueError("serialized checkpoint predictions not reproducible")
                obs["roundtrip_serialization_checked"] = True
            observed.append(obs)
    report = {"model_id": "TAI-025", "experiment": "FASTTRACK51_E0_SENTIMENT_THREE_REAL_HOLDOUTS",
              "source_sha256": MOVIE_SHA, "source_revision": MOVIE_REV,
              "dataset": "NLTK movie_reviews labelled film critiques, not general note sentiment",
              "independent_source_corpora": 1, "overlapping_split_trials": 3,
              "trials": observed, "selected_checkpoint_seed": 49,
              "model_source_checkpoint_created_by_this_experiment": True,
              "android_tested": False, "commercial_redistribution_approved": False,
              "evidence_level_unchanged": "E0",
              "blockers": ["checkpoint durable versioned publisher-independent distribution",
                           "independent domain holdout and license review", "Android testing"]}
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"model_id": report["model_id"], "trials": observed,
                      "promotion_applied": False}, sort_keys=True), flush=True)


if __name__ == "__main__":
    run()

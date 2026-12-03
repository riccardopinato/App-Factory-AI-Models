#!/usr/bin/env python3
"""FastTrack IA 5.0 — synthetic AI4I XGBoost repeated stratified split diagnostic.

No data leakage: excludes failure reason flags, IDs and outcome proxies.
Does NOT certify phone battery performance or publisher checkpoint.
"""
import hashlib
import io
import json
from pathlib import Path
from scripts.fasttrack50_real_campaigns import SENSOR_URL, SENSOR_SHA, SENSOR_REV, fetch


def describe(rows):
    metrics = ["roc_auc", "average_precision", "precision", "recall", "f1"]
    return {key: {"minimum": round(min(row[key] for row in rows), 6),
                  "maximum": round(max(row[key] for row in rows), 6),
                  "mean": round(sum(row[key] for row in rows) / len(rows), 6)}
            for key in metrics}


def run():
    import pandas as pd
    import numpy as np
    import xgboost as xgb
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score

    raw = fetch(SENSOR_URL, 2_000_000)
    if hashlib.sha256(raw).hexdigest() != SENSOR_SHA:
        raise ValueError("pinned synthetic AI4I dataset changed")
    df = pd.read_csv(io.BytesIO(raw))
    cols = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
            "Torque [Nm]", "Tool wear [min]"]
    required = cols + ["Type", "Machine failure"]
    if len(df) != 10000 or any(c not in df.columns for c in required):
        raise ValueError("unexpected source schema")
    X = df[cols].astype(np.float32).copy()
    X.columns = ["air_temp_K", "process_temp_K", "rotational_speed_rpm", "torque_Nm", "tool_wear_min"]
    for typ in ("L", "M", "H"):
        X["type_" + typ] = (df["Type"] == typ).astype(np.float32)
    y = df["Machine failure"].astype(int)
    if not 250 <= y.sum() <= 400:
        raise ValueError("unexpected failure distribution")
    rows = []
    for seed in (17, 29, 49, 71, 103):
        xtr, xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                               random_state=seed, stratify=y)
        model = xgb.XGBClassifier(n_estimators=90, max_depth=3, learning_rate=0.08,
                                  subsample=0.9, colsample_bytree=0.9,
                                  scale_pos_weight=float((len(ytr) - ytr.sum()) / ytr.sum()),
                                  objective="binary:logistic", n_jobs=2, random_state=seed)
        model.fit(xtr, ytr)
        probs = model.predict_proba(xte)[:, 1]
        decision = (probs >= 0.5).astype(int)
        pack = model.get_booster().save_raw()
        rows.append({"seed": seed, "test_rows": len(yte), "positive_test": int(yte.sum()),
                     "roc_auc": float(roc_auc_score(yte, probs)),
                     "average_precision": float(average_precision_score(yte, probs)),
                     "precision": float(precision_score(yte, decision, zero_division=0)),
                     "recall": float(recall_score(yte, decision, zero_division=0)),
                     "f1": float(f1_score(yte, decision, zero_division=0)),
                     "booster_bytes": len(pack)})
    return {"experiment": "FASTTRACK50_SENSOR_FIVE_HOLDOUTS_BATCH03", "model_id": "TAI-018",
            "source_dataset_sha256": SENSOR_SHA, "source_revision": SENSOR_REV,
            "synthetic_dataset": True, "dataset_rows": len(df), "feature_names": list(X.columns),
            "holdouts": rows, "summary": describe(rows),
            "model_artifact_under_10mb_each": all(r["booster_bytes"] < 10000000 for r in rows),
            "evidence_level_unchanged": "E0", "android_tested": False, "commercial_release_approved": False,
            "limits": "Multiple overlapping stratified splits of one synthetic industrial dataset, not phone battery telemetry or external independent dataset; no E3"}


def main():
    report = run()
    output = Path("build/fasttrack50-batch03-sensor.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"experiment": report["experiment"], "summary": report["summary"],
                      "candidate_promotion": False}, sort_keys=True))


if __name__ == "__main__":
    main()

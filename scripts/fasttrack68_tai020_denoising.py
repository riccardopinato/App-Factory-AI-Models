#!/usr/bin/env python3
"""TAI-020: two new denoising INT8 autoencoders, subject-disjoint UCI HAR.

Training uses WALKING only. Threshold/variant selection is confined to the
training-subject validation split; official heldout subjects are never used
to fit model, scaler or threshold. Diagnostic E0 unless verified and reviewed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from scripts.fasttrack56_har_int8 import collect, extract

VARIANTS = {
    "denoise": {"seed": 417, "widths": (96, 24, 96), "noise_std": 0.08, "epochs": 18},
    "sparse": {"seed": 619, "widths": (64, 12, 64), "noise_std": 0.15, "epochs": 20},
}
THRESHOLD_QUANTILES = (0.80, 0.85, 0.90, 0.925, 0.95, 0.975)
GATE = {"f1": 0.85, "recall": 0.85, "max_false_alarm": 0.20, "max_pack_exclusive": 10_000_000}


def select_validation_threshold(errors, labels):
    """Fixed candidate grid, using training-subject validation labels ONLY."""
    negatives = errors[~labels]
    if not len(negatives) or not np.any(labels):
        raise ValueError("validation must contain independent normal and anomaly examples")
    options = []
    for q in THRESHOLD_QUANTILES:
        threshold = float(np.quantile(negatives, q))
        pred = errors > threshold
        options.append({
            "quantile": q,
            "threshold": threshold,
            "val_f1": float(f1_score(labels, pred)),
            "val_recall": float(recall_score(labels, pred)),
            "val_false_alarm": float(np.mean(pred[~labels])),
        })
    eligible = [row for row in options if row["val_false_alarm"] <= 0.18]
    if not eligible:
        raise ValueError("training-validation calibration failed")
    return max(eligible, key=lambda x: (x["val_f1"], x["val_recall"], -x["val_false_alarm"])), options


def main(variant):
    import tensorflow as tf

    cfg = VARIANTS[variant]
    tf.keras.utils.set_random_seed(cfg["seed"])
    tf.config.threading.set_intra_op_parallelism_threads(2)
    (train, train_y, train_subject), (test, test_y, test_subject), source = extract()
    rng = np.random.default_rng(20261204)
    subjects = np.array(sorted(set(train_subject)))
    rng.shuffle(subjects)
    val_subjects = set(subjects[:6].tolist())
    fit_subjects = set(subjects[6:].tolist())
    test_subjects = set(test_subject.tolist())
    if not fit_subjects.isdisjoint(val_subjects) or not test_subjects.isdisjoint(set(subjects)):
        raise ValueError("train/validation/test subject leakage")

    fit_mask = np.isin(train_subject, list(fit_subjects)) & (train_y == 0)
    val_mask = np.isin(train_subject, list(val_subjects))
    scaler = StandardScaler().fit(train[fit_mask])
    transform = lambda x: np.clip(scaler.transform(x), -7, 7).astype(np.float32)
    fit_x, val_x = transform(train[fit_mask]), transform(train[val_mask])
    val_y = train_y[val_mask] != 0

    w1, bottleneck, w2 = cfg["widths"]
    model = tf.keras.Sequential([
        tf.keras.layers.Input((561,)),
        tf.keras.layers.GaussianNoise(cfg["noise_std"]),
        tf.keras.layers.Dense(w1, activation="relu"),
        tf.keras.layers.Dense(bottleneck, activation="relu"),
        tf.keras.layers.Dense(w2, activation="relu"),
        tf.keras.layers.Dense(561),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.0015), loss="mse")
    model.fit(fit_x, fit_x, batch_size=64, epochs=cfg["epochs"],
              validation_split=0.1, shuffle=True, verbose=0)

    def representative():
        stride = max(1, len(fit_x) // 160)
        for row in fit_x[::stride]:
            yield [row[None, :]]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    weights = converter.convert()
    val_errors = np.mean((val_x - collect(weights, val_x)) ** 2, axis=1)
    chosen, options = select_validation_threshold(val_errors, val_y)

    # Final holdout touched after architecture, weights and threshold are frozen.
    test_x, test_labels = transform(test), test_y != 0
    test_pred = np.mean((test_x - collect(weights, test_x)) ** 2, axis=1) > chosen["threshold"]
    metrics = {
        "binary_f1": round(float(f1_score(test_labels, test_pred)), 6),
        "anomaly_recall": round(float(recall_score(test_labels, test_pred)), 6),
        "anomaly_precision": round(float(precision_score(test_labels, test_pred)), 6),
        "normal_false_alarm_rate": round(float(np.mean(test_pred[~test_labels])), 6),
    }
    manifest = json.dumps({
        "feature_count": 561, "source_sha256": source["original_archive_sha256"],
        "train_only_walking": True, "fit_subjects": sorted(map(int, fit_subjects)),
        "validation_subjects": sorted(map(int, val_subjects)),
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "clip": 7, "threshold": chosen["threshold"], "variant": variant,
    }, sort_keys=True, separators=(",", ":")).encode()
    full_bytes = len(weights) + len(manifest)
    passed = (metrics["binary_f1"] >= GATE["f1"]
              and metrics["anomaly_recall"] >= GATE["recall"]
              and metrics["normal_false_alarm_rate"] <= GATE["max_false_alarm"]
              and full_bytes < GATE["max_pack_exclusive"])
    output = Path("build/fasttrack68/tai020") / variant
    output.mkdir(parents=True, exist_ok=True)
    (output / "model_int8.tflite").write_bytes(weights)
    (output / "preprocess.json").write_bytes(manifest)
    report = {
        "id": "TAI-020", "variant": variant,
        "experiment": "DENOISING_AUTOENCODER_SUBJECT_DISJOINT_HOLDOUT",
        "source": source, "model_sha256": hashlib.sha256(weights).hexdigest(),
        "preprocess_sha256": hashlib.sha256(manifest).hexdigest(),
        "full_pack_bytes": full_bytes, "architecture": cfg,
        "validation_options": options, "chosen_validation_threshold": chosen,
        "fit_subjects": sorted(map(int, fit_subjects)),
        "validation_subjects": sorted(map(int, val_subjects)),
        "heldout_subjects": sorted(map(int, test_subjects)),
        "official_heldout_metrics": metrics, "quality_gate_pass": bool(passed),
        "int8_inference_executed": True, "promotion_applied": False,
        "evidence_level_unchanged": "E0",
        "limitations": "Artificial other-UCI-HAR-activities anomalies; official fixed test used for evaluation only. No raw device sensors, falls, Android, FPR per user or commercial clearance.",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("TAI020_DENOISE_DIAGNOSTIC", json.dumps({
        "variant": variant, "quality_gate_pass": passed,
        "metrics": metrics, "full_pack_bytes": full_bytes, "sha256": report["model_sha256"],
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    main(parser.parse_args().variant)

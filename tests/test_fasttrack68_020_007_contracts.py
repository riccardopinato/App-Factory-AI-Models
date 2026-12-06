"""FastTrack 6.8: anti-leakage, immutable-source and non-promotion contracts."""
import ast
import json
import unittest
from scripts.validate_registry import ROOT


class Wave68Contracts(unittest.TestCase):
    def test_both_existing_levels_unchanged(self):
        models = json.loads((ROOT / "registry/MODELS.json").read_text())["models"]
        for key in ("TAI-007", "TAI-020"):
            row = next(m for m in models if m["id"] == key)
            self.assertEqual(row["evidence_level"], "E0")
            self.assertFalse(row["inference_tested"])

    def test_har_subject_holdout_and_int8(self):
        src = (ROOT / "scripts/fasttrack68_tai020_denoising.py").read_text()
        ast.parse(src)
        self.assertIn("np.random.default_rng(20261204)", src)
        self.assertIn("val_subjects", src)
        self.assertIn("fit_mask = np.isin(train_subject, list(fit_subjects)) & (train_y == 0)", src)
        self.assertIn("GaussianNoise", src)
        self.assertIn("converter.inference_input_type = tf.int8", src)
        self.assertIn("converter.inference_output_type = tf.int8", src)
        self.assertIn("chosen, options = select_validation_threshold", src)
        self.assertLess(src.index("chosen, options = select_validation_threshold"),
                        src.index("test_x, test_labels = transform(test)"))
        self.assertIn('"promotion_applied": False', src)

    def test_fixed_validation_threshold_selection(self):
        src = (ROOT / "scripts/fasttrack68_tai020_denoising.py").read_text()
        self.assertIn("THRESHOLD_QUANTILES = (0.80, 0.85, 0.90, 0.925, 0.95, 0.975)", src)
        self.assertIn('if row["val_false_alarm"] <= 0.18', src)
        self.assertIn('"f1": 0.85, "recall": 0.85', src)

    def test_yamnet_source_and_no_unpinned_model(self):
        src = (ROOT / "scripts/fasttrack68_tai007_reference_comparison.py").read_text()
        ast.parse(src)
        self.assertIn("43178fa4e1adb03a3a108bf5453061e89f8de89c", src)
        self.assertIn("d6f508a6a5cb9926f3e5d6fb20d21e2127c3d9eff42c37cf8e8b4c1f5c2b1948", src)
        self.assertIn("REFERENCE_SHA", src)
        self.assertIn("original_mel", src)
        self.assertIn('"promotion_applied": False', src)

    def test_original_yamnet_gate_not_relaxed(self):
        src = (ROOT / "scripts/fasttrack68_tai007_reference_comparison.py").read_text()
        self.assertIn('positive["cat_score"] >= 0.20', src)
        self.assertIn('positive["cat_rank"] <= 5', src)
        self.assertIn('gap >= 0.10', src)


if __name__ == "__main__":
    unittest.main()

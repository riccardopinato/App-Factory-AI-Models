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
        import numpy as np
        from scripts.fasttrack68_tai020_denoising import select_validation_threshold
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 1.0, 1.1])
        labels = np.array([False, False, False, False, True, True, True])
        selected, options = select_validation_threshold(scores, labels)
        self.assertEqual(len(options), 6)
        self.assertLessEqual(selected["val_false_alarm"], 0.18)

    def test_yamnet_source_and_no_unpinned_model(self):
        src = (ROOT / "scripts/fasttrack68_tai007_reference_comparison.py").read_text()
        ast.parse(src)
        self.assertIn("43178fa4e1adb03a3a108bf5453061e89f8de89c", src)
        self.assertIn("d6f508a6a5cb9926f3e5d6fb20d21e2127c3d9eff42c37cf8e8b4c1f5c2b1948", src)
        self.assertIn("REFERENCE_SHA", src)
        self.assertIn("original_mel", src)
        self.assertIn('"promotion_applied": False', src)

    def test_original_yamnet_gate_not_relaxed(self):
        from scripts.fasttrack68_tai007_reference_comparison import quality
        self.assertFalse(quality({"cat_score": 0.53125, "cat_rank": 143},
                                 [{"cat_score": 0.71875}])["fixed_gate_pass"])
        self.assertTrue(quality({"cat_score": 0.8, "cat_rank": 1},
                                [{"cat_score": 0.1}, {"cat_score": 0.4}])["fixed_gate_pass"])


if __name__ == "__main__":
    unittest.main()

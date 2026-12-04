"""Fast Track 4.9 contract tests: fake evidence must never produce a certification."""
import copy
import json
import unittest

from scripts.fasttrack49_certification import (LOCK, REGISTRY, build, check_lane,
                                               record, rights_clear)


class FastTrack49CertificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
        cls.lock = json.loads(LOCK.read_text(encoding="utf-8"))

    def test_exact_frozen_52_models_and_all_lanes(self):
        report = build(self.registry, self.lock)
        self.assertEqual(report["total"], 52)
        self.assertEqual(report["counts"],
                         {"E0": 19, "E1": 0, "E2": 1, "E3": 32, "E4": 0, "E5": 0})
        self.assertEqual(check_lane(report, "quality"), 32)
        self.assertEqual(check_lane(report, "source"), 1)
        self.assertEqual(check_lane(report, "candidate"), 19)
        self.assertEqual(check_lane(report, "release"), 52)

    def test_no_new_model_may_enter_during_freeze(self):
        altered = copy.deepcopy(self.registry)
        model = copy.deepcopy(altered["models"][-1])
        model["id"] = "TAI-053"
        altered["models"].append(model)
        with self.assertRaisesRegex(ValueError, "COHORT_DRIFT"):
            build(altered, self.lock)

    def test_no_silent_deletion_or_order_change(self):
        altered = copy.deepcopy(self.registry)
        altered["models"][0], altered["models"][1] = altered["models"][1], altered["models"][0]
        with self.assertRaisesRegex(ValueError, "COHORT_DRIFT"):
            build(altered, self.lock)

    def test_E3_without_inference_proof_fails(self):
        row = next(copy.deepcopy(m) for m in self.registry["models"] if m["evidence_level"] == "E3")
        row["inference_tested"] = False
        with self.assertRaisesRegex(AssertionError, "cannot claim E3"):
            check_lane({"models": [record(row)]}, "quality")

    def test_E3_without_verified_complete_pack_fails(self):
        row = next(copy.deepcopy(m) for m in self.registry["models"] if m["evidence_level"] == "E3")
        row["pack_verified_bytes"] = None
        with self.assertRaisesRegex(AssertionError, "cannot claim E3"):
            check_lane({"models": [record(row)]}, "quality")

    def test_android_grade_without_real_device_fails(self):
        row = copy.deepcopy(self.registry["models"][0])
        row["evidence_level"] = "E4"
        row["device_tested"] = False
        with self.assertRaisesRegex(AssertionError, "cannot claim E4"):
            check_lane({"models": [record(row)]}, "release")

    def test_consumer_use_without_exact_pack_rights_fails(self):
        row = copy.deepcopy(self.registry["models"][0])
        row["consumer_integrated"] = True
        self.assertFalse(rights_clear(row))
        with self.assertRaisesRegex(AssertionError, "no consumer adoption"):
            check_lane({"models": [record(row)]}, "release")

    def test_wake_E3_missing_semantic_proof_fails(self):
        row = next(copy.deepcopy(m) for m in self.registry["models"] if m["id"] == "TAI-029")
        row["frontend_exact_test"]["negative_pass"] = 0
        with self.assertRaisesRegex(AssertionError, "wakeword E3 requires"):
            check_lane({"models": [record(row)]}, "quality")

    def test_wake_E3_missing_original_frontend_fails(self):
        row = next(copy.deepcopy(m) for m in self.registry["models"] if m["id"] == "TAI-031")
        row["frontend_exact_test"]["frontend"] = "approximate scipy STFT"
        with self.assertRaisesRegex(AssertionError, "wakeword E3 requires"):
            check_lane({"models": [record(row)]}, "quality")

    def test_vad_false_positive_prohibits_E3(self):
        row = next(copy.deepcopy(m) for m in self.registry["models"] if m["id"] == "TAI-030")
        self.assertEqual(row["evidence_level"], "E2")
        self.assertFalse(record(row)["wake_original_frontend_e3_verified"])
        row["evidence_level"] = "E3"
        with self.assertRaisesRegex(AssertionError, "wakeword E3 requires"):
            check_lane({"models": [record(row)]}, "quality")

    def test_registered_source_and_testing_are_distinct(self):
        rnnoise = next(m for m in self.registry["models"] if m["id"] == "TAI-038")
        result = record(rnnoise)
        self.assertEqual(result["stage"], "E3")
        self.assertTrue(result["pack_under_limit_verified"])
        self.assertTrue(result["linux_inference_observed"])
        self.assertEqual(result["pack_bytes"], 7339208)
        self.assertIn("diverse_real_audio_with_positive_negative_false_accept_reject", result["gaps"])
        self.assertFalse(result["commercial_rights_approved"])


if __name__ == "__main__":
    unittest.main()

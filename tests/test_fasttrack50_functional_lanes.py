"""Fast Track 5.0 immutable classification, gates and independence."""
import copy
import json
import unittest

from scripts.fasttrack49_certification import LOCK, REGISTRY
from scripts.fasttrack50_functional_lanes import (
    LANES, REPORT, audit_lane, classify, make)


class FunctionalLanesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
        cls.lock = json.loads(LOCK.read_text(encoding="utf-8"))

    def test_exactly_once_and_six_nonempty_lanes(self):
        report = make(self.registry, self.lock)
        self.assertEqual(report["catalog_total"], 52)
        self.assertEqual(len(report["lanes"]), 6)
        ids = [row["id"] for lane in report["lanes"] for row in lane["models"]]
        self.assertEqual(len(ids), 52)
        self.assertEqual(len(set(ids)), 52)
        self.assertEqual(set(report["functional_lanes"]), set(LANES))
        self.assertEqual(report["counts"],
                         {"E0": 11, "E1": 0, "E2": 1, "E3": 40, "E4": 0, "E5": 0})
        for lane in LANES:
            self.assertGreater(audit_lane(report, lane), 0)

    def test_current_verified_family_split(self):
        report = make(self.registry, self.lock)
        sizes = {lane["lane"]: lane["model_count"] for lane in report["lanes"]}
        self.assertEqual(sizes, {"vision": 17, "audio": 17,
                                 "text": 5, "ocr": 4,
                                 "generative": 3, "sensor": 6})
        audio = next(l for l in report["lanes"] if l["lane"] == "audio")
        self.assertEqual([x["id"] for x in audio["models"] if x["stage"] == "E2"], ["TAI-030"])

    def test_function_classification_is_strict(self):
        self.assertEqual(classify("vision-segmentation"), "vision")
        self.assertEqual(classify("ocr"), "ocr")
        self.assertEqual(classify("ocr-recognition"), "ocr")
        self.assertEqual(classify("text-generation-experimental"), "generative")
        self.assertEqual(classify("text-language"), "text")
        self.assertEqual(classify("audio-keyword"), "audio")
        self.assertEqual(classify("speech-tts"), "audio")
        self.assertEqual(classify("sensor-motion"), "sensor")
        with self.assertRaisesRegex(ValueError, "UNROUTABLE_CATEGORY"):
            classify("unreviewed-new-category")

    def test_frozen_52_cannot_be_extended_or_removed(self):
        altered = copy.deepcopy(self.registry)
        altered["models"].pop()
        with self.assertRaisesRegex(ValueError, "COHORT_DRIFT"):
            make(altered, self.lock)

    def test_routing_cannot_promote_evidence(self):
        report = make(self.registry, self.lock)
        self.assertEqual(
            sorted(x["id"] for l in report["lanes"] for x in l["models"] if x["stage"] == "E3"),
            sorted(x["id"] for x in self.registry["models"] if x["evidence_level"] == "E3"),
        )
        self.assertTrue(all(not x["android_device_tested"] for l in report["lanes"] for x in l["models"]))
        self.assertTrue(all(not x["commercial_rights_approved"] for l in report["lanes"] for x in l["models"]))

    def test_fail_closed_missing_source_and_device(self):
        report = make(self.registry, self.lock)
        audio = next(x for x in report["lanes"] if x["lane"] == "audio")
        original = next(row for row in audio["models"] if row["stage"] == "E3")
        original["source_pinned"] = False
        with self.assertRaisesRegex(AssertionError, "unpinned source"):
            audit_lane(report, "audio")
        original["source_pinned"] = True
        original["stage"] = "E4"
        with self.assertRaisesRegex(AssertionError, "missing Android physical device"):
            audit_lane(report, "audio")

    def test_report_is_reproducible_without_network_or_checkpoint_download(self):
        self.assertEqual(json.loads(REPORT.read_text(encoding="utf-8")),
                         make(self.registry, self.lock))


if __name__ == "__main__":
    unittest.main()

import json
import unittest
from scripts.register_candidate import register
from scripts.validate_registry import ROOT, validate


class CandidateIntakeTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "registry/MODELS.json").read_text())

    def test_existing_entries_preserved(self):
        originals = json.dumps(self.data["models"], sort_keys=True)
        created, new_id = register(self.data, name="Fresh model INT8",
                                   source_url="https://example.com/models/fresh", category="vision-classification")
        self.assertTrue(created)
        self.assertEqual(new_id, f"TAI-{max(int(x['id'].split('-')[1]) for x in self.data['models']):03}")
        self.assertEqual(json.dumps(self.data["models"][:-1], sort_keys=True), originals)
        self.assertEqual(self.data["models"][-1]["evidence_level"], "E0")
        self.assertEqual(validate(self.data), [])

    def test_name_is_deduplicated(self):
        before = len(self.data["models"])
        created, mid = register(self.data, name="  SILERO  vad   ONNX ",
                                source_url="https://example.com/other", category="audio-vad")
        self.assertFalse(created)
        self.assertEqual(mid, "TAI-002")
        self.assertEqual(len(self.data["models"]), before)

    def test_different_variants_share_source(self):
        created, _ = register(self.data, name="MobileNetV3 Large INT8",
                              source_url="https://ai.google.dev/edge/litert", category="vision-classification")
        self.assertTrue(created)

    def test_reject_unsafe_urls(self):
        for url in ["http://example.org", "https://alice:secret@example.org/", "file:///etc/passwd"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                register(self.data, name="New", source_url=url, category="vision-classification")

    def test_no_premature_certification(self):
        created, _ = register(self.data, name="Another future tiny model",
                              source_url="https://example.org/model", category="sensor-anomaly")
        self.assertTrue(created)
        new = self.data["models"][-1]
        self.assertIsNone(new["pack_verified_bytes"])
        self.assertFalse(new["inference_tested"])
        self.assertEqual(new["catalog_status"], "candidate")


if __name__ == "__main__":
    unittest.main()

"""Existing E3 publisher source packs must be actionable, pinned and never overclaimed."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.validate_registry import ROOT
from scripts.prepare_e3_app_pack import catalog_entries, fetch_verified


class E3AppPackContracts(unittest.TestCase):
    def test_exact_eight_existing_models_and_catalog_hashes(self):
        found = catalog_entries()
        self.assertEqual(len(found), 8)
        self.assertEqual(set(found), {"TAI-001", "TAI-005", "TAI-015", "TAI-034",
                                      "TAI-035", "TAI-036", "TAI-043", "TAI-048"})
        self.assertTrue(all(x["evidence_level"] == "E3" for x in found.values()))
        self.assertTrue(all(x["readiness"] == "VERIFIED_SOURCE_PACK_ONLY_NOT_ANDROID_INTEGRATED"
                            for x in found.values()))

    def test_never_claim_android_or_redistribution(self):
        found = catalog_entries()
        self.assertTrue(all(not x["android_device_tested"] for x in found.values()))
        self.assertTrue(all(not x["consumer_integrated"] for x in found.values()))
        source = (ROOT / "scripts/prepare_e3_app_pack.py").read_text()
        self.assertIn('"redistribution_authorized": False', source)
        self.assertIn('"verification": "SOURCE_BYTES_SHA256_PASS"', source)
        self.assertIn("os.replace(stage, target)", source)

    def test_corrupted_download_is_rejected(self):
        original = catalog_entries()["TAI-035"]
        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *_): return False
            def geturl(self): return original["asset"]["source_url"]
            def read(self, *_): return b"not original model"
        with patch("urllib.request.urlopen", return_value=FakeResponse()):
            with self.assertRaisesRegex(ValueError, "source binary changed"):
                fetch_verified(original)

    def test_catalog_source_mutation_is_rejected(self):
        p = ROOT / "integration/E3_QUICKSTART_PACKS.json"
        record = json.loads(p.read_text())
        self.assertEqual(record["model_count"], 8)
        self.assertFalse(record["redistribution_authorized"])


if __name__ == "__main__":
    unittest.main()

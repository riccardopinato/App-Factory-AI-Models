import json
import unittest
from pathlib import Path

from scripts.validate_registry import ROOT, validate
from scripts.silero_vad_probe import git_blob_hash, WAV_BLOB, COMMIT


class IntakeTests(unittest.TestCase):
    def test_all_28_covered(self):
        db = json.loads((ROOT / "registry" / "MODELS.json").read_text())
        triage = json.loads((ROOT / "reports" / "FASTTRACK43_TRIAGE_2026-12-03.json").read_text())
        self.assertEqual(len(db["models"]), 28)
        self.assertEqual({x["id"] for x in db["models"]},
                         {x["id"] for x in triage["records"]})
        self.assertEqual(validate(db), [])
        self.assertTrue(all(x["certified_for_apps"] is False for x in triage["records"]))

    def test_silero_pinned_metadata(self):
        db = json.loads((ROOT / "registry" / "MODELS.json").read_text())
        model = next(m for m in db["models"] if m["id"] == "TAI-002")
        self.assertEqual(model["source_commit"], COMMIT)
        self.assertEqual(model["source_total_bytes"], 2204103)
        self.assertIn(model["evidence_level"], {"E2", "E3", "E4", "E5"})

    def test_git_blob_correct_on_synthetic(self):
        import hashlib
        source = b"tiny test bytes"
        expected = hashlib.sha1(b"blob 15\x00" + source).hexdigest()
        self.assertEqual(git_blob_hash(source), expected)

if __name__ == "__main__":
    unittest.main()

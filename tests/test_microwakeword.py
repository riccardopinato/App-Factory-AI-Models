import json
import unittest
from scripts.validate_registry import ROOT, validate

class MicroWakeWordSourceTests(unittest.TestCase):
    def test_two_independent_v2_models(self):
        data = json.loads((ROOT / "registry" / "MODELS.json").read_text())
        self.assertEqual(validate(data), [])
        a = {m["id"]: m for m in data["models"]}
        for mid in ("TAI-029", "TAI-030"):
            self.assertEqual(a[mid]["parent_id"], "TAI-006")
            self.assertEqual(a[mid]["source_repo"], "esphome/micro-wake-word-models")
            self.assertIn(a[mid]["evidence_level"], {"E2", "E3", "E4", "E5"})
            self.assertLess(a[mid]["source_total_bytes"], 10000000)
            self.assertEqual(len(a[mid]["source_assets"]), 2)

if __name__ == "__main__":
    unittest.main()

import json
import unittest
from scripts.check_catalog_immutability import compare
from scripts.validate_registry import ROOT


class ImmutableCatalogTests(unittest.TestCase):
    def setUp(self):
        self.before = json.loads((ROOT / "registry" / "MODELS.json").read_text())
        self.after = json.loads((ROOT / "registry" / "MODELS.json").read_text())

    def test_no_change(self):
        self.assertEqual(compare(self.before, self.after), [])

    def test_deletion_is_blocked(self):
        self.after["models"] = self.after["models"][1:]
        self.assertIn("deleted", " ".join(compare(self.before, self.after)))

    def test_silent_rename_is_blocked(self):
        self.after["models"][0]["name"] = "Silently renamed"
        self.assertIn("renamed", " ".join(compare(self.before, self.after)))

    def test_rename_with_alias_is_allowed(self):
        old_name = self.after["models"][0]["name"]
        self.after["models"][0]["name"] = "Rebranded model"
        self.after["models"][0]["aliases"] = [old_name]
        self.assertEqual(compare(self.before, self.after), [])

    def test_evidence_downgrade_blocked(self):
        self.after["models"][0]["evidence_level"] = "E0"
        self.assertIn("downgraded", " ".join(compare(self.before, self.after)))

    def test_rejection_record_is_allowed(self):
        self.after["models"][0]["catalog_status"] = "rejected"
        self.after["models"][0]["decision_reason"] = "False positives"
        self.assertEqual(compare(self.before, self.after), [])


if __name__ == "__main__":
    unittest.main()

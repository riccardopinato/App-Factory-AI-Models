import json
import unittest
from scripts.validate_registry import ROOT,validate

class Gemma4SourceIntake(unittest.TestCase):
    def setUp(self):
        self.db=json.loads((ROOT/"registry/MODELS.json").read_text())
        self.rows={m["id"]:m for m in self.db["models"]}
    def test_exact_five_preserved_variants(self):
        self.assertEqual(len(self.rows),42)
        self.assertEqual(set(self.rows) & {f"TAI-{i:03d}" for i in range(38,43)},
                         {f"TAI-{i:03d}" for i in range(38,43)})
    def test_no_fake_certification_or_10mb_exception(self):
        self.assertEqual(validate(self.db),[])
        for i in range(38,43):
            row=self.rows[f"TAI-{i:03d}"]
            self.assertEqual(row["evidence_level"],"E0")
            self.assertEqual(row["catalog_status"],"hold")
            self.assertIsNone(row["pack_verified_bytes"])
            self.assertIsNone(row["pack_sha256"])
            self.assertFalse(row["inference_tested"])
            self.assertFalse(row["device_tested"])
            self.assertFalse(row["consumer_integrated"])
            self.assertEqual(row["license_status"],"review_required")
    def test_canonical_source_variants_distinct(self):
        models=[self.rows[f"TAI-{i:03d}"] for i in range(38,43)]
        self.assertEqual(len({m["name"] for m in models}),5)
        self.assertEqual(len({m["source_url"] for m in models}),5)

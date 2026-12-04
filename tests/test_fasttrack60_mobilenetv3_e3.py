"""Fail-closed tests for TAI-003 Arm original INT8-internal classifier E3 evidence."""
import json
import unittest
from scripts.validate_registry import ROOT, validate

class ArmMobileNetE3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db=json.loads((ROOT/"registry/MODELS.json").read_text())
        cls.row=next(m for m in cls.db["models"] if m["id"]=="TAI-003")

    def test_exact_publisher_source_and_limited_e3(self):
        row=self.row
        self.assertEqual(validate(self.db),[])
        self.assertEqual(row["evidence_level"],"E3")
        self.assertEqual(row["source_repo"],"Arm/mobilenet-v3-small-int8-litert")
        self.assertEqual(row["source_commit"],"0b9acaaed20112352ee720ad002653930fe98c8b")
        self.assertEqual(row["source_type"],"hf_revision_sha")
        self.assertEqual(row["pack_verified_bytes"],2952376)
        self.assertEqual(row["pack_sha256"],"6a6b1d103220c1c2b45e297c58659b8dad5664850c0234791311ea8de6bfbb6e")
        self.assertEqual(row["source_assets"][0]["sha256"],row["pack_sha256"])
        self.assertTrue(row["inference_tested"])
        self.assertEqual(row["certification_evidence"]["source_pr_head_sha"],"347d7bdb0b484107a60afff6019c57d7958098be")
        self.assertEqual(row["certification_evidence"]["run_url"],"https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47328038797")
        self.assertLess(row["pack_verified_bytes"],10000000)

    def test_original_real_photos_and_no_false_android_claims(self):
        row=self.row
        proof=row["certification_evidence"]
        self.assertEqual(proof["real_photo_count"],2)
        self.assertTrue(proof["blank_negative_executed"])
        self.assertEqual(proof["image_1_sha256"],"f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a")
        self.assertEqual(proof["image_2_sha256"],"d4cb12ea8a768582562e1f1c0c930ea6fc4757f5b66551b986b41498efd75ca1")
        self.assertTrue(proof["float32_input"])
        self.assertTrue(proof["int8_internal"])
        self.assertTrue(proof["int8_logits_output"])
        self.assertFalse(row["device_tested"])
        self.assertFalse(row["consumer_integrated"])
        self.assertFalse(proof["commercial_rights_approved"])
        self.assertEqual(row["catalog_status"],"candidate")
        self.assertIn("E3 only:",row["certification_scope"])
        self.assertIn("FLOAT32",row["certification_limits"])

    def test_only_two_actual_promotions_in_original_remaining_20(self):
        grades={level:sum(m["evidence_level"]==level for m in self.db["models"])
                for level in ("E0","E1","E2","E3","E4","E5")}
        self.assertEqual(grades,{"E0":11,"E1":0,"E2":1,"E3":40,"E4":0,"E5":0})

if __name__=="__main__":
    unittest.main()

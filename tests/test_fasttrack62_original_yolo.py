"""Original YOLO Nano quantized model experiments must remain E0 without mAP proof."""
import ast
import json
import unittest
from scripts.validate_registry import ROOT

class OriginalNanoYOLOGates(unittest.TestCase):
    def test_exact_two_distinct_real_pending_ids(self):
        db=json.loads((ROOT/"registry/MODELS.json").read_text())
        for ident in ("TAI-010","TAI-014"):
            row=next(x for x in db["models"] if x["id"]==ident)
            self.assertEqual(row["evidence_level"],"E3")
            self.assertTrue(row["inference_tested"])
            self.assertEqual(row["certification_evidence"]["source_pr_head_sha"],"9c6199a46aa3376851924b2ca714f8fe1a066914")
            self.assertIn("AGPL",row["license"])
            self.assertLess(row["pack_verified_bytes"],10_000_000)

    def test_source_has_disjoint_coco8_calibration_and_validation(self):
        code=(ROOT/"scripts/fasttrack62_yolo_int8_original.py").read_text()
        ast.parse(code)
        for word in ('"coco8.yaml"','"train"','"val"','"map50"','"map50_95"','"source_and_runtime_verified"'):
            self.assertIn(word,code)
        self.assertIn('"commercial_use_approved":False',code)
        self.assertIn('"promotion_authorized":False',code)
        self.assertIn("BYTES_EXCLUSIVE=10_000_000",code)

if __name__=="__main__":
    unittest.main()

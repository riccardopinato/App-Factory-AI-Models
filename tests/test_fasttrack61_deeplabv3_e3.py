"""Original PASCAL segmentation masks and source identity must substantiate E3."""
import json
import unittest
from scripts.validate_registry import ROOT,validate

RUN="https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47337563649"
HEAD="d4c2ffae87530bc9226dc2f6668378b0947ebc05"
MODEL_SHA="e993b00474b75da6b424da30bc1e548305b397ea43a8facf20365c06165123ab"

class OriginalDeeplabVOCProof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db=json.loads((ROOT/"registry/MODELS.json").read_text())
        cls.seg=next(x for x in cls.db["models"] if x["id"]=="TAI-044")
        cls.yam=next(x for x in cls.db["models"] if x["id"]=="TAI-007")

    def test_exact_publisher_original_model_and_real_mask_proof(self):
        x=self.seg
        self.assertEqual(validate(self.db),[])
        self.assertEqual(x["evidence_level"],"E3")
        self.assertTrue(x["inference_tested"])
        self.assertEqual(x["source_commit"],"0c7fa190bf31f82314319a85201e8f79d8937e94")
        self.assertEqual(x["source_sha256"],MODEL_SHA)
        self.assertEqual(x["pack_sha256"],MODEL_SHA)
        self.assertEqual(x["pack_verified_bytes"],1006324)
        self.assertLess(x["pack_verified_bytes"],10_000_000)
        ev=x["certification_evidence"]
        self.assertEqual(ev["run_url"],RUN)
        self.assertEqual(ev["source_pr_head_sha"],HEAD)
        self.assertEqual(ev["original_annotated_pair_count"],4)
        self.assertEqual(ev["foreground_mean_iou"],0.283321)
        self.assertGreaterEqual(ev["foreground_mean_iou"],0.25)
        self.assertEqual(len(ev["original_image_sha256s"]),4)
        self.assertEqual(len(ev["original_mask_sha256s"]),4)
        self.assertIn("E3 only:",x["certification_scope"])
        self.assertIn("FOUR",x["certification_limits"])
        self.assertFalse(x["device_tested"])
        self.assertFalse(x["consumer_integrated"])
        self.assertFalse(ev["commercial_rights_approved"])

    def test_yamnet_int8_failed_real_proof_not_auto_certified(self):
        self.assertEqual(self.yam["evidence_level"],"E0")
        self.assertFalse(self.yam["inference_tested"])
        self.assertIsNone(self.yam["pack_verified_bytes"])
        self.assertEqual(self.seg["catalog_status"],"candidate")

    def test_no_other_bulk_promotions(self):
        counts={grade:sum(x["evidence_level"]==grade for x in self.db["models"])
                for grade in ("E0","E1","E2","E3","E4","E5")}
        self.assertEqual(counts,{"E0":11,"E1":0,"E2":1,"E3":40,"E4":0,"E5":0})

if __name__=="__main__":
    unittest.main()

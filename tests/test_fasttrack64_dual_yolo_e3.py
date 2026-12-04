"""Original Ultralytics YOLO INT8 Linux mAP proof and AGPL release HOLD."""
import json,unittest
from scripts.validate_registry import ROOT,validate

ORIGINAL_HEAD="9c6199a46aa3376851924b2ca714f8fe1a066914"
ORIGINAL_RUN="https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47343617151"
EXPECTED={
 "TAI-010":{"bytes":2835657,"sha":"674bfabfde8c2f4cb15bd8f0c26707f8d595185199f402b2e79b5afd61e4eb4a","map50":0.568857,"map":0.350164,"int8":196,"upstream":"0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"},
 "TAI-014":{"bytes":3280355,"sha":"1adfeb9ad3eeb6c803c6ff1f5b9bb5f1cd8f071a03f058341f1b7b7a7d36e8d6","map50":0.609268,"map":0.367699,"int8":162,"upstream":"f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"}
}
class OriginalYOLOINT8TechnicalE3(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.db=json.loads((ROOT/"registry/MODELS.json").read_text())
 def test_both_original_source_quantized_model_and_independent_quality(self):
  self.assertEqual(validate(self.db),[])
  for id,expected in EXPECTED.items():
   x=next(m for m in self.db["models"] if m["id"]==id);e=x["certification_evidence"]
   with self.subTest(id=id):
    self.assertEqual(x["evidence_level"],"E3")
    self.assertTrue(x["inference_tested"])
    self.assertEqual(x["pack_verified_bytes"],expected["bytes"])
    self.assertEqual(x["pack_sha256"],expected["sha"])
    self.assertLess(x["pack_verified_bytes"],10000000)
    self.assertEqual(x["source_sha256"],expected["upstream"])
    self.assertEqual(e["source_pr_head_sha"],ORIGINAL_HEAD)
    self.assertEqual(e["run_url"],ORIGINAL_RUN)
    self.assertEqual(e["map50"],expected["map50"])
    self.assertEqual(e["map50_95"],expected["map"])
    self.assertEqual(e["internal_int8_tensor_count"],expected["int8"])
    self.assertEqual(e["val_image_count"],4)
    self.assertEqual(e["input_dtype"],"float32")
    self.assertEqual(e["output_dtype"],"float32")
    self.assertIn("E3 only:",x["certification_scope"])
 def test_both_agpl_enterprise_integration_hold(self):
  for id in EXPECTED:
   x=next(m for m in self.db["models"] if m["id"]==id)
   with self.subTest(id=id):
    self.assertEqual(x["catalog_status"],"hold")
    self.assertEqual(x["license_status"],"review_required")
    self.assertIn("AGPL",x["license"])
    self.assertFalse(x["certification_evidence"]["commercial_rights_approved"])
    self.assertFalse(x["device_tested"])
    self.assertFalse(x["consumer_integrated"])
 def test_only_genuine_two_new_e3(self):
  count={k:sum(m["evidence_level"]==k for m in self.db["models"]) for k in ("E0","E1","E2","E3","E4","E5")}
  self.assertEqual(count,{"E0":12,"E1":0,"E2":1,"E3":39,"E4":0,"E5":0})
if __name__=="__main__":unittest.main()

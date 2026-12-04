"""Exact-source genuine DTLN E3 proof and mandatory commercial/mobile holds."""
import json,unittest
from scripts.validate_registry import ROOT,validate

class OriginalDTLN039E3(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.db=json.loads((ROOT/"registry/MODELS.json").read_text())
  cls.m=next(x for x in cls.db["models"] if x["id"]=="TAI-039")
 def test_original_two_stage_source_weight_and_quality(self):
  x=self.m;e=x["certification_evidence"]
  self.assertEqual(validate(self.db),[])
  self.assertEqual(x["evidence_level"],"E3")
  self.assertEqual(x["source_commit"],"1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc")
  self.assertEqual(x["pack_verified_bytes"],1027232)
  self.assertEqual(x["pack_sha256"],"e9cbb98d621dea24ecb7d5927b6464656e09438ed708f034e2a22709f5384fe1")
  self.assertEqual([a["bytes"] for a in x["source_assets"]],[377776,649456])
  self.assertEqual(e["source_pr_head_sha"],"8168171d3309a8857422d4afb28d0ad7cc20322c")
  self.assertEqual(e["run_url"],"https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47339029076")
  self.assertEqual(e["fixed_dsp_delay_samples"],384)
  self.assertEqual(e["positive_si_sdr_gains"],6)
  self.assertEqual(len(e["si_sdr_gain_db"]),6)
  self.assertGreater(min(e["si_sdr_gain_db"]),0)
  self.assertTrue(x["inference_tested"])
  self.assertIn("E3 only:",x["certification_scope"])
 def test_disallow_mobile_or_license_claim(self):
  self.assertFalse(self.m["device_tested"])
  self.assertFalse(self.m["consumer_integrated"])
  self.assertFalse(self.m["certification_evidence"]["commercial_rights_approved"])
  self.assertEqual(self.m["license_status"],"unreviewed")
  self.assertEqual(self.m["catalog_status"],"candidate")
 def test_frozen_real_stages(self):
  self.assertEqual({k:sum(m["evidence_level"]==k for m in self.db["models"]) for k in ("E0","E1","E2","E3","E4","E5")},{"E0":15,"E1":0,"E2":1,"E3":36,"E4":0,"E5":0})
if __name__=="__main__":unittest.main()

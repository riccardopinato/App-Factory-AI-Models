"""Immutable original DeepFilterNet3 source, native DSP and measured 6/6 real speech E3 proof."""
import json,unittest
from scripts.validate_registry import ROOT,validate

class DeepFilterNet3E3Evidence(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.db=json.loads((ROOT/"registry/MODELS.json").read_text())
  cls.m=next(x for x in cls.db["models"] if x["id"]=="TAI-040")
 def test_original_publisher_checkpoint_full_model_under10mb(self):
  x=self.m;e=x["certification_evidence"]
  self.assertEqual(validate(self.db),[])
  self.assertEqual(x["evidence_level"],"E3")
  self.assertTrue(x["inference_tested"])
  self.assertEqual(x["source_commit"],"d375b2d8309e0935d165700c91da9de862a99c31")
  self.assertEqual(x["source_sha256"],"49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2")
  self.assertEqual(x["pack_verified_bytes"],8716140)
  self.assertEqual(x["pack_sha256"],"30e797b66034facaa1b2ae771d8a636d20e534ca9605f99c381caa4cf7678251")
  self.assertLess(x["pack_verified_bytes"],10000000)
  self.assertEqual([a["bytes"] for a in x["source_assets"]],[8714073,2067])
  self.assertEqual(e["source_pr_head_sha"],"59c0975026366936f61682b1446ef4fc2316d7c1")
  self.assertEqual(e["run_url"],"https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47342910382")
 def test_real_native_original_audio_not_mobile_or_consumer(self):
  x=self.m;e=x["certification_evidence"]
  self.assertEqual(e["genuine_speakers"],2)
  self.assertEqual(e["paired_noise_conditions"],6)
  self.assertEqual(e["positive_si_sdr_gains"],6)
  self.assertTrue(all(y>7 for y in e["si_sdr_gain_db"]))
  self.assertIn("E3 only:",x["certification_scope"])
  self.assertIn("not installed native",x["certification_limits"])
  self.assertFalse(x["device_tested"])
  self.assertFalse(x["consumer_integrated"])
  self.assertFalse(e["commercial_rights_approved"])
  self.assertEqual(x["license_status"],"unreviewed")
  self.assertEqual(x["catalog_status"],"candidate")
 def test_only_one_new_promoted(self):
  counts={k:sum(m["evidence_level"]==k for m in self.db["models"]) for k in ("E0","E1","E2","E3","E4","E5")}
  self.assertEqual(counts,{"E0":11,"E1":0,"E2":1,"E3":40,"E4":0,"E5":0})
  self.assertEqual(next(x for x in self.db["models"] if x["id"]=="TAI-010")["evidence_level"],"E3")
  self.assertEqual(next(x for x in self.db["models"] if x["id"]=="TAI-014")["evidence_level"],"E3")
if __name__=="__main__":unittest.main()

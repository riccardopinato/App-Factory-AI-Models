"""Original ESPHome unsupported experimental wake binary narrow E3, full HOLD for apps."""
import json,unittest
from scripts.validate_registry import ROOT,validate

class ExperimentalOriginalWakeE3(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.db=json.loads((ROOT/"registry/MODELS.json").read_text())
  cls.m=next(x for x in cls.db["models"] if x["id"]=="TAI-006")
 def test_true_distinct_immutable_publisher_binary_and_manifest(self):
  self.assertEqual(validate(self.db),[])
  x=self.m;e=x["certification_evidence"]
  self.assertEqual(x["evidence_level"],"E3")
  self.assertEqual(x["name"],"microWakeWord V2 experimental — Choo Choo Homie")
  self.assertIn("microWakeWord",x["aliases"])
  self.assertEqual(x["source_commit"],"40ff33f57f8fc6ad71a75ef085abbf742495b225")
  self.assertEqual(x["source_sha256"],"02dcdc62eea8293071975c718661b7e36131a77cbfd1eb57b8e01059ae7a302b")
  self.assertEqual(x["pack_verified_bytes"],62562)
  self.assertEqual(x["pack_sha256"],"18806d0361b6dfefebc20d07e82adb767190948804776de2bf42ba658c874cbb")
  self.assertEqual([a["bytes"] for a in x["source_assets"]],[62112,450])
  self.assertEqual(e["run_url"],"https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47349188778")
  self.assertEqual(e["source_pr_head_sha"],"d62328cea654e698fb0079c12d9042542a9c510a")
  self.assertEqual(e["original_frontend"],"pymicro-features==2.0.2")
  self.assertEqual(e["positive_synthetic_TTS_hits"],2)
  self.assertEqual(e["positive_synthetic_TTS_trials"],3)
  self.assertEqual(e["negative_false_activations"],0)
  self.assertEqual(e["negative_trials"],5)
  self.assertTrue(x["inference_tested"])
 def test_experimental_unsupported_and_no_Android_or_product_release(self):
  x=self.m;e=x["certification_evidence"]
  self.assertEqual(x["catalog_status"],"hold")
  self.assertEqual(e["publisher_support_status"],"EXPERIMENTAL_UNSUPPORTED")
  self.assertIn("espeak-ng artificially synthesized",x["certification_limits"])
  self.assertIn("E3 only:",x["certification_scope"])
  self.assertFalse(x["device_tested"])
  self.assertFalse(x["consumer_integrated"])
  self.assertFalse(e["commercial_rights_approved"])
 def test_no_other_bulk_promotions(self):
  counts={k:sum(m["evidence_level"]==k for m in self.db["models"]) for k in ("E0","E1","E2","E3","E4","E5")}
  self.assertEqual(counts,{"E0":11,"E1":0,"E2":1,"E3":40,"E4":0,"E5":0})
  self.assertEqual(next(x for x in self.db["models"] if x["id"]=="TAI-007")["evidence_level"],"E0")
  self.assertEqual(next(x for x in self.db["models"] if x["id"]=="TAI-020")["evidence_level"],"E0")
if __name__=="__main__":unittest.main()

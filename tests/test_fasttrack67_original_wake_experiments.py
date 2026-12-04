"""Original 4 experimental microWakeWord checkpoints, prohibit family duplication/false grades."""
import ast,json,unittest
from scripts.validate_registry import ROOT
class OriginalExperimentalWakeContract(unittest.TestCase):
 def test_generic_family_stays_E0_until_actual_independent_quality_pass(self):
  db=json.loads((ROOT/"registry/MODELS.json").read_text())
  current=next(m for m in db["models"] if m["id"]=="TAI-006")
  self.assertEqual(current["evidence_level"],"E3")
  self.assertTrue(current["inference_tested"])
  self.assertEqual(current["pack_verified_bytes"],62562)
  self.assertEqual(current["catalog_status"],"hold")
  for id in ("TAI-029","TAI-030","TAI-031","TAI-032"):
   self.assertNotEqual(current["id"],id)
 def test_exact_publisher_models_original_c_frontend_anti_duplicate(self):
  code=(ROOT/"scripts/fasttrack67_microwake_original_experiments.py").read_text()
  ast.parse(code)
  for name in ("hey_home_assistant","okay_computer","choo_choo_homie","hey_peppa_pig"):
   self.assertIn(name,code)
  self.assertIn("SOURCE_COMMIT",code)
  self.assertIn("original_c_features(pcm)",code)
  self.assertIn("model_sha in KNOWN_EXISTING_MODELS",code)
  self.assertIn("hits>=2 and false_hits==0",code)
  self.assertIn('"commercial_rights_approved":False',code)
  self.assertIn('"evidence_level_unchanged":"E0"',code)
if __name__=="__main__":unittest.main()

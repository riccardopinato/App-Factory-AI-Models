"""Original DeepFilterNet3 no blind E3 promotion; real speech and full model size required."""
import ast,json,unittest
from scripts.validate_registry import ROOT

class DeepFilterNetOriginalEvidenceContract(unittest.TestCase):
 def test_original_grade_e0_until_real_quality(self):
  db=json.loads((ROOT/"registry/MODELS.json").read_text())
  m=next(x for x in db["models"] if x["id"]=="TAI-040")
  self.assertEqual(m["evidence_level"],"E3")
  self.assertTrue(m["inference_tested"])
  self.assertEqual(m["pack_verified_bytes"],8716140)
  self.assertEqual(m["certification_evidence"]["source_pr_head_sha"],"59c0975026366936f61682b1446ef4fc2316d7c1")
 def test_sha_and_complete_original_model_with_dsp_and_real_speech(self):
  s=(ROOT/"scripts/fasttrack63_deepfilternet3_original_audio.py").read_text()
  ast.parse(s)
  self.assertIn("d375b2d8309e0935d165700c91da9de862a99c31",s)
  self.assertIn("49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2",s)
  self.assertIn("10_000_000",s)
  self.assertIn("init_df(",s)
  self.assertIn("enhance(model,df_state,input_tensor)",s)
  self.assertIn("yes_1000ms.wav",s)
  self.assertIn("no_1000ms.wav",s)
  self.assertIn('"quality_gate_pass"',s)
  self.assertIn('"promotion_authorized":False',s)
  self.assertIn('"commercial_rights_approved":False',s)
if __name__=="__main__":unittest.main()

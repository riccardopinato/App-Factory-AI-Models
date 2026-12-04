"""Original UCI HAR 30 subjects and no leakage into calibration E0 evidence."""
import ast,json,unittest
from scripts.validate_registry import ROOT
class HarSubjectBlindContract(unittest.TestCase):
 def test_E0_remains_until_independent_test_pass(self):
  db=json.loads((ROOT/"registry/MODELS.json").read_text())
  m=next(x for x in db["models"] if x["id"]=="TAI-020")
  self.assertEqual(m["evidence_level"],"E0")
  self.assertFalse(m["inference_tested"])
 def test_training_subjects_select_before_official_holdout(self):
  s=(ROOT/"scripts/fasttrack65_har_anomaly_trainval.py").read_text()
  ast.parse(s)
  self.assertIn("np.random.default_rng(20261204)",s)
  self.assertIn("fit_mask&(train_y==0)",s)
  self.assertIn("val_mask",s)
  self.assertIn("cv.inference_input_type=tf.int8",s)
  self.assertIn("cv.inference_output_type=tf.int8",s)
  self.assertIn("selected=max(allowed",s)
  self.assertLess(s.index("selected=max(allowed"),s.index("xte=preprocess(te)"))
  self.assertIn("quality_gate_pass",s)
  self.assertIn('"E3_promoted":False',s)
if __name__=="__main__":unittest.main()

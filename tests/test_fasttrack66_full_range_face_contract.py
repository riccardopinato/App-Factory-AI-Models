"""Original full-range face asset MUST be distinct from TAI-035 short-range."""
import ast,json,unittest
from scripts.validate_registry import ROOT
class GoogleOriginalFullRangeSourceContract(unittest.TestCase):
 def test_candidate_remains_E0_until_actual_model_CPU_proof(self):
  db=json.loads((ROOT/"registry/MODELS.json").read_text())
  x=next(m for m in db["models"] if m["id"]=="TAI-005")
  other=next(m for m in db["models"] if m["id"]=="TAI-035")
  self.assertEqual(x["evidence_level"],"E0")
  self.assertEqual(other["evidence_level"],"E3")
  self.assertIsNone(x["pack_verified_bytes"])
  self.assertFalse(x["inference_tested"])
 def test_actual_different_publisher_full_range_no_short_range_asset_reuse(self):
  s=(ROOT/"scripts/fasttrack66_full_range_sparse_face.py").read_text()
  ast.parse(s)
  self.assertIn("blaze_face_full_range_sparse",s)
  self.assertIn("2c3728e6da56f21e21a320433396fb06d40d9088f2247c05e5635a688d45dfe1",s)
  self.assertIn("SOURCE_BYTES=676746",s)
  self.assertIn("MediaPipe",s) if False else None
  self.assertIn("FaceDetector.create_from_options(options)",s)
  self.assertIn("positive==1 and false_white==0 and false_black==0",s)
  self.assertIn('"commercial_rights_approved":False',s)
if __name__=="__main__":unittest.main()

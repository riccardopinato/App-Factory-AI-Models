"""Original BlazeFace full-range E3 must be unique and scope-restricted."""
import json,unittest
from scripts.validate_registry import ROOT,validate

class OriginalSparseFullRangeFaceE3(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.db=json.loads((ROOT/"registry/MODELS.json").read_text())
  cls.face=next(x for x in cls.db["models"] if x["id"]=="TAI-005")
  cls.short=next(x for x in cls.db["models"] if x["id"]=="TAI-035")
 def test_authentic_google_checkpoint_identity_and_quality(self):
  self.assertEqual(validate(self.db),[])
  x=self.face;e=x["certification_evidence"]
  self.assertEqual(x["name"],"MediaPipe BlazeFace sparse full-range float16 Face Detection")
  self.assertIn("MediaPipe Face Detection",x["aliases"])
  self.assertEqual(x["evidence_level"],"E3")
  self.assertEqual(x["pack_verified_bytes"],676746)
  self.assertEqual(x["pack_sha256"],"2c3728e6da56f21e21a320433396fb06d40d9088f2247c05e5635a688d45dfe1")
  self.assertEqual(x["source_sha256"],x["pack_sha256"])
  self.assertTrue(x["inference_tested"])
  self.assertEqual(e["source_pr_head_sha"],"eae339eab5845abbd907041b25e9bf43e766f6bd")
  self.assertEqual(e["run_url"],"https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47347072761")
  self.assertEqual(e["actual_face_count"],1)
  self.assertGreater(e["face_score"],.9)
  self.assertEqual(e["white_blank_false_faces"],0)
  self.assertEqual(e["black_blank_false_faces"],0)
  self.assertTrue(e["executed_model_matches_gcs"])
 def test_not_reused_short_range_or_approved_for_app(self):
  self.assertEqual(self.short["evidence_level"],"E3")
  self.assertNotEqual(self.short["pack_sha256"],self.face["pack_sha256"])
  self.assertIn("E3 only:",self.face["certification_scope"])
  self.assertFalse(self.face["device_tested"])
  self.assertFalse(self.face["consumer_integrated"])
  self.assertFalse(self.face["certification_evidence"]["commercial_rights_approved"])
 def test_no_bulk_promotion(self):
  counts={k:sum(m["evidence_level"]==k for m in self.db["models"]) for k in ("E0","E1","E2","E3","E4","E5")}
  self.assertEqual(counts,{"E0":12,"E1":0,"E2":1,"E3":39,"E4":0,"E5":0})
  self.assertEqual(next(m for m in self.db["models"] if m["id"]=="TAI-020")["evidence_level"],"E0")
if __name__=="__main__":unittest.main()

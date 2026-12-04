"""TAI-025: English NLTK movie-review-only technical E3; explicitly no Notes/app release."""
import json,unittest
from scripts.validate_registry import ROOT,validate

class SentimentDonorScopeTests(unittest.TestCase):
 def test_original_checkpoint_and_narrow_scope(self):
  catalog=json.loads((ROOT/"registry/MODELS.json").read_text())
  row=next(x for x in catalog["models"] if x["id"]=="TAI-025")
  self.assertEqual(row["evidence_level"],"E3")
  self.assertEqual(row["pack_verified_bytes"],718004)
  self.assertEqual(row["pack_sha256"],"e59c07ea8162ce7565c5fbd49159c33010d7cd0afd9d591f6ffe212838fbe472")
  self.assertEqual(row["source_commit"],"70ae5037cb92be604cc79feadbb8019c240a50b7")
  self.assertEqual(row["certification_evidence"]["selected_seed"],49)
  self.assertEqual(row["certification_evidence"]["heldout_per_split"],500)
  self.assertTrue(row["inference_tested"])
  self.assertFalse(row["device_tested"])
  self.assertFalse(row["consumer_integrated"])
  self.assertIn("exactly the original NLTK movie_reviews dataset",row["certification_scope"])
  self.assertNotEqual(row.get("commercial_rights",{}).get("review_status"),"approved_for_recorded_scope")
  self.assertEqual(validate(catalog),[])

 def test_frozen_total_and_derived_matrices(self):
  m=json.loads((ROOT/"reports/FASTTRACK49_CERTIFICATION_MATRIX.json").read_text())
  f=json.loads((ROOT/"reports/FASTTRACK50_FUNCTIONAL_LANES.json").read_text())
  self.assertEqual(m["total"],52)
  self.assertEqual(m["counts"],{"E0": 11,"E1":0,"E2":1,"E3": 40,"E4":0,"E5":0})
  self.assertEqual(f["counts"],m["counts"])
  self.assertEqual(next(x for x in m["models"] if x["id"]=="TAI-025")["lane"],"quality")

if __name__=="__main__":unittest.main()

"""TAI-052: original two-stage Magenta style transfer E3 only on Linux original photo fixtures."""
import json,unittest
from scripts.validate_registry import ROOT,validate

class StyleTransferDonorScopeTests(unittest.TestCase):
 def test_original_two_stage_source_and_narrow_scope(self):
  db=json.loads((ROOT/"registry/MODELS.json").read_text())
  row=next(x for x in db["models"] if x["id"]=="TAI-052")
  self.assertEqual(row["evidence_level"],"E3")
  self.assertEqual(row["pack_verified_bytes"],3113236)
  self.assertEqual(row["pack_sha256"],"3967c07defe09a3b1608f0634ea2a5761511e8c8f5a2ada9414ba9f64a03e175")
  self.assertEqual(sum(a["bytes"] for a in row["source_assets"]),3113236)
  self.assertTrue(all(len(a["sha256"])==64 for a in row["source_assets"]))
  self.assertEqual(row["certification_evidence"]["output_conditions"],4)
  self.assertEqual(row["certification_evidence"]["external_io_type"],"float32")
  self.assertTrue(row["inference_tested"])
  self.assertFalse(row["device_tested"])
  self.assertFalse(row["consumer_integrated"])
  self.assertIn("two unique SHA-pinned photographs",row["certification_scope"])
  self.assertEqual(validate(db),[])

 def test_registry_and_derived_matrices(self):
  m=json.loads((ROOT/"reports/FASTTRACK49_CERTIFICATION_MATRIX.json").read_text())
  f=json.loads((ROOT/"reports/FASTTRACK50_FUNCTIONAL_LANES.json").read_text())
  self.assertEqual(m["total"],52)
  self.assertEqual(m["counts"],{"E0": 17,"E1":0,"E2":1,"E3": 34,"E4":0,"E5":0})
  self.assertEqual(f["counts"],m["counts"])
  self.assertEqual(next(x for x in m["models"] if x["id"]=="TAI-052")["lane"],"quality")

if __name__=="__main__":unittest.main()

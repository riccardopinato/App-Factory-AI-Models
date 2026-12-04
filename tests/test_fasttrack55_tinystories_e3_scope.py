"""TinyStories 1M & 3M: real source-pinned quantized INT8 E3 on three English prefixes only."""
import json,unittest
from scripts.validate_registry import ROOT,validate

EXPECTED={
 "TAI-016":("roneneldan/TinyStories-1M","2ad005d9b1e727d4a7ed107816c44aff9f78935f",3385114,"aef091c2f4fb86a0c8917ff534390787ef2f2f02af0e8dd3113e9eaa6c2f77db"),
 "TAI-017":("roneneldan/TinyStories-3M","b5df929c931c7ce8f811abed7c8757d734b6d337",7179947,"606686c4aa51708f0555e58fb148ef01ec5ee916eeeaefae471306e6d94c4f79"),
}

class TinyStoriesQuantizedSourceTests(unittest.TestCase):
 def test_original_and_compact_verified_individually(self):
  db=json.loads((ROOT/"registry/MODELS.json").read_text())
  self.assertEqual(validate(db),[])
  for mid,(repo,rev,pack_size,sha) in EXPECTED.items():
   row=next(x for x in db["models"] if x["id"]==mid)
   self.assertEqual(row["evidence_level"],"E3")
   self.assertEqual(row["source_repo"],repo)
   self.assertEqual(row["source_commit"],rev)
   self.assertEqual(row["source_type"],"hf_revision_sha")
   self.assertEqual(row["pack_verified_bytes"],pack_size)
   self.assertEqual(row["pack_sha256"],sha)
   self.assertTrue(row["inference_tested"])
   self.assertFalse(row["device_tested"])
   self.assertFalse(row["consumer_integrated"])
   self.assertEqual(row["certification_evidence"]["top1_matches"],3)
   self.assertTrue(all(x>0.998 for x in row["certification_evidence"]["logit_cosines"]))
   self.assertIn("three source-authored English story prompts",row["certification_scope"])
   self.assertIn("not a publisher-original gguf",row["certification_limits"].lower())

 def test_frozen_stage_counts_after_two_promotions(self):
  m=json.loads((ROOT/"reports/FASTTRACK49_CERTIFICATION_MATRIX.json").read_text())
  f=json.loads((ROOT/"reports/FASTTRACK50_FUNCTIONAL_LANES.json").read_text())
  count={"E0": 15,"E1":0,"E2":1,"E3": 36,"E4":0,"E5":0}
  self.assertEqual(m["total"],52)
  self.assertEqual(m["counts"],count)
  self.assertEqual(f["counts"],count)
  g=next(x for x in f["lanes"] if x["lane"]=="generative")
  self.assertEqual(g["counts"]["E3"],2)
  self.assertEqual(g["counts"]["E0"],1)

if __name__=="__main__":unittest.main()

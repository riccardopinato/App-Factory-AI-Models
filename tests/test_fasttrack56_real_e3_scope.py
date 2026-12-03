"""Five real source-trained models in one PR: four narrow E3, one strict E0 HOLD."""
import json,unittest
from scripts.validate_registry import ROOT,validate

EXPECTED={
 "TAI-012":(76953,"d71bc332850995702d41df8ab010b165790cff151672586601faf4682fc7e9f0","1e2acd9a2085fadf3d8145c12d3d22af853320d52294a6590c2eaf75fdc05227"),
 "TAI-018":(79617,"d836fe144f968999acdcd24a161931842b1d0ec311feea26242cc53535a5858c","3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4"),
 "TAI-021":(33931,"876a96dd8a082bf12b043a6023cb7ebff17dc19253fc8ba02ecf3b64190d5ecc","49650f2341b26d886b46b3f4fb8fed59e30300b17550f1ee4a768b3106cf93a0"),
 "TAI-023":(46375,"32078503acddbc8233125f925346e11163b55af18b5fdc22ae35e7686e243d6e","c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"),
}
RUN="https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47231646125"

class FiveRealModelE3ScopeTests(unittest.TestCase):
 def test_original_publisher_sources_and_holdouts_with_exact_scopes(self):
  db=json.loads((ROOT/"registry/MODELS.json").read_text())
  self.assertEqual(validate(db),[])
  for mid,(size,pack,source) in EXPECTED.items():
   row=next(x for x in db["models"] if x["id"]==mid)
   self.assertEqual(row["evidence_level"],"E3")
   self.assertEqual(row["catalog_status"],"candidate")
   self.assertEqual(row["source_type"],"publisher_sha256")
   self.assertEqual(row["source_sha256"],source)
   self.assertEqual(row["pack_verified_bytes"],size)
   self.assertEqual(row["pack_sha256"],pack)
   self.assertTrue(row["inference_tested"])
   self.assertFalse(row["device_tested"])
   self.assertFalse(row["consumer_integrated"])
   self.assertEqual(row["certification_evidence"]["run_url"],RUN)
   self.assertTrue(row["certification_evidence"]["hash_pinned_second_training_pass"])
   self.assertIn("E3 only:",row["certification_scope"])
   self.assertTrue(any(x in row["certification_limits"].lower() for x in ("not", "no ")))
   self.assertFalse(row["certification_evidence"]["android_tested"])
  xgb=next(x for x in db["models"] if x["id"]=="TAI-012")
  self.assertIn("not a Battery Guard telemetry predictor",xgb["certification_limits"])
  kw=next(x for x in db["models"] if x["id"]=="TAI-021")
  self.assertEqual(kw["certification_evidence"]["metrics"]["speakersTest"],268)
  activity=next(x for x in db["models"] if x["id"]=="TAI-023")
  self.assertEqual(activity["certification_evidence"]["metrics"]["holdoutSubjects"],9)

 def test_autoencoder_quality_fail_closed(self):
  db=json.loads((ROOT/"registry/MODELS.json").read_text())
  row=next(x for x in db["models"] if x["id"]=="TAI-020")
  self.assertEqual(row["evidence_level"],"E0")
  proof=row["fasttrack56_real_quality_trial"]
  self.assertFalse(proof["gate_pass"])
  self.assertLess(proof["anomaly_recall"],proof["required_recall"])
  self.assertFalse(row["inference_tested"])
  self.assertFalse(row["device_tested"])

 def test_exact_frozen_stage_counts(self):
  m=json.loads((ROOT/"reports/FASTTRACK49_CERTIFICATION_MATRIX.json").read_text())
  f=json.loads((ROOT/"reports/FASTTRACK50_FUNCTIONAL_LANES.json").read_text())
  expected={"E0":21,"E1":0,"E2":1,"E3":30,"E4":0,"E5":0}
  self.assertEqual(m["total"],52)
  self.assertEqual(m["counts"],expected)
  self.assertEqual(f["counts"],expected)
  sensor=next(x for x in f["lanes"] if x["lane"]=="sensor")
  self.assertEqual(sensor["counts"]["E3"],3)
  self.assertEqual(sensor["counts"]["E0"],3)

if __name__=="__main__":unittest.main()

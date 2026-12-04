import json
import unittest
from scripts.validate_registry import ROOT,validate

class FastTrack44TriageTests(unittest.TestCase):
    def test_exactly_23_previously_unverified(self):
        db=json.loads((ROOT/"registry/MODELS.json").read_text())
        triage=json.loads((ROOT/"reports/FASTTRACK44_E0_23_TRIAGE.json").read_text())
        self.assertEqual(validate(db),[])
        self.assertEqual(len(triage["records"]),23)
        model_by_id={m["id"]:m for m in db["models"]}
        self.assertEqual({m["id"] for m in db["models"] if "intake_status" in m},
                         {t["id"] for t in triage["records"]})
        self.assertTrue(all(not t["certified"] for t in triage["records"]))
        # Historical triage report is immutable; later waves may advance only
        # explicitly audited IDs without retroactively rewriting the old 23.
        wave48_progress = {
            "TAI-016": "SOURCE_PINNED_LAB_INT8_E3_NARROW_LINUX_CPU",
            "TAI-017": "SOURCE_PINNED_LAB_INT8_E3_NARROW_LINUX_CPU",
            "TAI-027": "EXACT_SOURCE_PACK_E3_SINGLE_REAL_DEMO_DB_DETECTION_ONLY",
            "TAI-019": "SOURCE_PINNED_LAB_LIGHTGBM_E3_NARROW_LINUX_CPU",
        }
        for row in triage["records"]:
            obj=model_by_id[row["id"]]
            if row["id"] in wave48_progress:
                self.assertEqual(obj["intake_status"],wave48_progress[row["id"]])
                if row["id"] == "TAI-019":
                    self.assertEqual(obj["evidence_level"],"E3")
                    self.assertEqual(obj["pack_verified_bytes"],100485)
                    self.assertIn("red-vs-white",obj["certification_scope"])
                elif row["id"] == "TAI-027":
                    self.assertEqual(obj["evidence_level"],"E3")
                    self.assertEqual(obj["pack_verified_bytes"],4_923_617)
                    self.assertIn("certification_evidence",obj)
                else:
                    self.assertEqual(obj["evidence_level"],"E3")
                    self.assertEqual(obj["catalog_status"],"candidate")
                    self.assertTrue(obj["inference_tested"])
                    self.assertLess(obj["pack_verified_bytes"],10_000_000)
                    self.assertFalse(obj["device_tested"])
                    self.assertFalse(obj["original_publisher_reference_wave48"]["quantized_checkpoint_found"])
            else:
                self.assertEqual(obj["intake_status"],row["status"])
                self.assertEqual(obj["intake_reason"],row["reason"])
            self.assertTrue(all(ref in model_by_id for ref in row["prior_verified_sources"]))
        self.assertEqual(model_by_id["TAI-006"]["related_model_ids"],["TAI-029","TAI-030","TAI-031","TAI-032"])
        self.assertEqual(model_by_id["TAI-015"]["model_asset_kind"],"mediapipe_task_bundle_zip")
        self.assertEqual(model_by_id["TAI-015"]["evidence_level"],"E3")
    def test_no_fake_certification(self):
        db=json.loads((ROOT/"registry/MODELS.json").read_text())
        # TAI-019 is now a source-trained, source-hash-pinned E3 only for
        # original UCI-186 red/white wine inference on Linux CPU.
        m=next(x for x in db["models"] if x["id"]=="TAI-019")
        self.assertEqual(m["evidence_level"],"E3")
        self.assertEqual(m["catalog_status"],"candidate")
        self.assertIn("red-vs-white",m["certification_scope"])
        self.assertFalse(m["device_tested"])
        xgb=next(x for x in db["models"] if x["id"]=="TAI-018")
        self.assertEqual(xgb["evidence_level"],"E3")
        self.assertIn("red-vs-white",xgb["certification_scope"])
        self.assertFalse(xgb["device_tested"])
        promoted=next(x for x in db["models"] if x["id"]=="TAI-026")
        self.assertEqual(promoted["evidence_level"],"E3")
        self.assertIn("exactly the original English SMS dataset",promoted["certification_scope"])
        self.assertFalse(promoted["device_tested"])
        self.assertFalse(promoted["consumer_integrated"])
        film=next(x for x in db["models"] if x["id"]=="TAI-025")
        self.assertEqual(film["evidence_level"],"E3")
        self.assertIn("exactly the original NLTK movie_reviews dataset",film["certification_scope"])
        self.assertFalse(film["device_tested"])
if __name__=="__main__":
    unittest.main()

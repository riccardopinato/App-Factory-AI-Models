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
        for row in triage["records"]:
            obj=model_by_id[row["id"]]
            self.assertEqual(obj["intake_status"],row["status"])
            self.assertEqual(obj["intake_reason"],row["reason"])
            self.assertTrue(all(ref in model_by_id for ref in row["prior_verified_sources"]))
        self.assertEqual(model_by_id["TAI-006"]["related_model_ids"],["TAI-029","TAI-030","TAI-031","TAI-032"])
        self.assertEqual(model_by_id["TAI-015"]["model_asset_kind"],"mediapipe_task_bundle_zip")
        self.assertEqual(model_by_id["TAI-015"]["evidence_level"],"E3")
    def test_no_fake_certification(self):
        db=json.loads((ROOT/"registry/MODELS.json").read_text())
        for mid in ("TAI-018","TAI-019","TAI-025","TAI-026"):
            m=next(x for x in db["models"] if x["id"]==mid)
            self.assertEqual(m["evidence_level"],"E0")
            self.assertEqual(m["catalog_status"],"hold")
if __name__=="__main__":
    unittest.main()

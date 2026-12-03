import json
import unittest
from scripts.fasttext_lid_smoke import CASES,QUALITY_FIXTURE

class SixLocaleCases(unittest.TestCase):
    def test_scoped_e3_not_device(self):
        data=json.loads((QUALITY_FIXTURE.parents[1] / "registry" / "MODELS.json").read_text())
        model=next(m for m in data["models"] if m["id"]=="TAI-001")
        self.assertEqual(model["evidence_level"],"E3")
        self.assertFalse(model["device_tested"])
        self.assertIn("34/34",model["certification_scope"])

    def test_six_locales_equal_sample_counts(self):
        data=json.loads(QUALITY_FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(len(data["cases"]),30)
        self.assertEqual(set(data["supported_locales"]),{"it","en","es","fr","de","pt"})
        for loc in data["supported_locales"]:
            self.assertEqual(len([s for s in data["cases"] if s["locale"]==loc]),5)
        self.assertEqual(len({s["case_id"] for s in data["cases"]}),30)
        self.assertTrue(all(len(s["text"])>65 for s in data["cases"]))
    def test_prior_baseline_four_cases_retained(self):
        self.assertEqual({x for x,_ in CASES},{"it","en","es","fr"})

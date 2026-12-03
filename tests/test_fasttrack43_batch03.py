import json
import unittest
from scripts.validate_registry import ROOT,validate
from scripts.microwakeword_probe import NAMES
from scripts.vision_person_probe import FIXTURES

class Batch03Tests(unittest.TestCase):
    def test_registered_source_candidates(self):
        db=json.loads((ROOT/"registry/MODELS.json").read_text())
        self.assertEqual(validate(db),[])
        names={x["id"]:x for x in db["models"]}
        self.assertTrue({"TAI-031","TAI-032","TAI-033"} <= set(names))
        for mid in ("TAI-031","TAI-032","TAI-033"):
            self.assertLess(names[mid]["source_total_bytes"],10_000_000)
        for mid in ("TAI-031","TAI-032"):
            self.assertEqual(names[mid]["evidence_level"],"E3")
            self.assertTrue(names[mid]["frontend_exact_test"]["state_retained"])
            self.assertGreaterEqual(names[mid]["frontend_exact_test"]["positive_pass"], 2)
            self.assertEqual(names[mid]["frontend_exact_test"]["negative_pass"], 3)
        native=names["TAI-033"]
        self.assertEqual(native["evidence_level"],"E3")
        self.assertEqual(native["catalog_status"],"candidate")
        self.assertTrue(native["inference_tested"])
        self.assertTrue(native["native_exact_assets_verified"])
        self.assertIn("47130886984",native["test_evidence_url"])
        self.assertEqual(NAMES["TAI-031"],"hey_jarvis")
        self.assertEqual(NAMES["TAI-032"],"hey_mycroft")
        self.assertEqual(set(FIXTURES),{"person","no_person"})

if __name__=="__main__":
    unittest.main()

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
            self.assertEqual(names[mid]["evidence_level"],"E1" if mid=="TAI-033" else "E2")
            self.assertLess(names[mid]["source_total_bytes"],10_000_000)
        self.assertEqual(names["TAI-033"]["catalog_status"],"hold")
        self.assertFalse(names["TAI-033"]["inference_tested"])
        self.assertEqual(NAMES["TAI-031"],"hey_jarvis")
        self.assertEqual(NAMES["TAI-032"],"hey_mycroft")
        self.assertEqual(set(FIXTURES),{"person","no_person"})

if __name__=="__main__":
    unittest.main()

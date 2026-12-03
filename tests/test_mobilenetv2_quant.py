import json
import unittest
from scripts.validate_registry import ROOT,validate
from scripts.mobilenetv2_quant_probe import SOURCE_COMMIT,EXPECTED_CAT_CLASS,FIXTURE_GIT_BLOB

class MobileNetV2Tests(unittest.TestCase):
    def test_pinned_source_pack(self):
        db=json.loads((ROOT/"registry/MODELS.json").read_text())
        self.assertEqual(validate(db),[])
        m=next(x for x in db["models"] if x["id"]=="TAI-008")
        self.assertEqual(m["source_commit"],SOURCE_COMMIT)
        self.assertEqual(m["source_total_bytes"],3605643)
        self.assertIn(m["evidence_level"],("E1","E2","E3"))
        self.assertEqual(EXPECTED_CAT_CLASS,286)
        self.assertEqual(len(FIXTURE_GIT_BLOB),40)

"""Original 512/128 DTLN fixed latency and no quality-faking test contract."""
import ast
import json
import unittest
from scripts.validate_registry import ROOT

class DTLN039SourceContract(unittest.TestCase):
    def test_strict_original_E0_not_forced_certified(self):
        data=json.loads((ROOT/"registry/MODELS.json").read_text())
        model=next(x for x in data["models"] if x["id"]=="TAI-039")
        self.assertEqual(model["evidence_level"],"E3")
        self.assertTrue(model["inference_tested"])
        self.assertEqual(model["pack_verified_bytes"],1027232)
        self.assertEqual(model["certification_evidence"]["source_pr_head_sha"],"8168171d3309a8857422d4afb28d0ad7cc20322c")

    def test_fixed_source_architecture_latency_and_no_test_search(self):
        code=(ROOT/"scripts/fasttrack62_dtln_384_original.py").read_text()
        ast.parse(code)
        self.assertIn("DELAY=512-128",code)
        self.assertIn("start+DELAY:end+DELAY",code)
        self.assertNotIn("np.argmax",code)
        self.assertNotIn("range(-128",code)
        self.assertIn("SOURCE_COMMIT",code)
        self.assertIn('quality_gate_pass',code)
        self.assertIn('"promotion_authorized":False',code)
        self.assertIn('"commercial_rights_approved":False',code)

if __name__=="__main__":
    unittest.main()

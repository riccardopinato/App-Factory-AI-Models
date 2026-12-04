import unittest
from scripts.check_android_emulator_inference import evaluate

class EmulatorEvidenceTests(unittest.TestCase):
    def test_exact_native_result(self):
        r=evaluate("I/flutter: TINYAI_ANDROID_INFER_OK input=1960 output=4 model=18800 latencyMs=24")
        self.assertEqual(r["result"], "PASS")
        self.assertFalse(r["e4_granted"])

    def test_missing_result_rejected(self):
        with self.assertRaises(ValueError):
            evaluate("I/flutter: Flutter started")

    def test_failed_runtime_rejected(self):
        with self.assertRaises(ValueError):
            evaluate("TINYAI_ANDROID_INFER_FAIL plugin error")

    def test_duplicate_success_rejected(self):
        with self.assertRaises(ValueError):
            evaluate("TINYAI_ANDROID_INFER_OK input=2 output=4 model=18800 latencyMs=8\n" * 2)

    def test_wrong_model_rejected(self):
        with self.assertRaises(ValueError):
            evaluate("TINYAI_ANDROID_INFER_OK input=2 output=4 model=0 latencyMs=8")

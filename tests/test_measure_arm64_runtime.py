import unittest
from scripts.measure_arm64_runtime import MODEL_SHA,MODEL_BYTES,CPU_RUNTIME,KOTLIN

class CPUBridgeTests(unittest.TestCase):
    def test_pinned_model_and_cpu_only_runtime(self):
        self.assertEqual(MODEL_BYTES,18800)
        self.assertEqual(len(MODEL_SHA),64)
        self.assertEqual(CPU_RUNTIME,"org.tensorflow:tensorflow-lite:2.17.0")
        self.assertNotIn("gpu",CPU_RUNTIME)
    def test_real_callable_inference_path(self):
        for x in ('"tinyai_cpu_probe"','"infer"',"itp.run(input, output)",
                  "result.success","TINYAI_RUNTIME_FAILURE"):
            self.assertIn(x,KOTLIN)
        self.assertNotIn("INTERNET",KOTLIN)

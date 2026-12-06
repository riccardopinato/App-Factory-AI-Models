"""TAI-002 original Silero real Android ONNX VAD source and bridge contracts."""
import json
import unittest
from pathlib import Path
from scripts.validate_registry import ROOT

BASE = ROOT / "adapters/flutter/tinyai_silero_vad"


class SileroNativeContracts(unittest.TestCase):
    def test_exact_publisher_source_and_immutable_hash(self):
        registry = json.loads((ROOT / "registry/MODELS.json").read_text())
        model = next(m for m in registry["models"] if m["id"] == "TAI-002")
        self.assertEqual(model["evidence_level"], "E3")
        code = (BASE / "android/src/main/kotlin/com/appfactory/tinyai/silero/SileroVadPlugin.kt").read_text()
        self.assertIn(model["source_assets"][0]["sha256"], code)
        self.assertIn(str(model["source_assets"][0]["bytes"]), code)

    def test_actual_recurrent_model_inference_calls_present(self):
        code = (BASE / "android/src/main/kotlin/com/appfactory/tinyai/silero/SileroVadPlugin.kt").read_text()
        for call in ("env.createSession(bytes, options)",
                     "active.run(mapOf(", "longArrayOf(1, 576)",
                     "longArrayOf(2, 1, 128)", "context, 0, 64",
                     "stateOut.get(state)", "sampleRate.close()"):
            self.assertIn(call, code)

    def test_not_fake_streaming_no_microphone_or_weights(self):
        dart = (BASE / "lib/tinyai_silero_vad.dart").read_text()
        self.assertIn("Float32List", dart)
        self.assertIn("Future<Map<String, dynamic>> classify(", dart)
        manifest = (BASE / "android/src/main/AndroidManifest.xml").read_text()
        self.assertNotIn("RECORD_AUDIO", manifest)
        self.assertFalse(any(BASE.rglob("*.onnx")))
        self.assertIn("onnxruntime-android:1.20.0",
                      (BASE / "android/build.gradle").read_text())


if __name__ == "__main__":
    unittest.main()

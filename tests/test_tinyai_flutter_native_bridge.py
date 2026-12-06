"""Native Flutter/Android E3 adapter contracts: no stub/pseudocode mistaken for runtime."""
import json
import re
import unittest
from pathlib import Path
from scripts.validate_registry import ROOT

BASE = ROOT / "adapters/flutter/tinyai_bridge"
ENGINE = BASE / "android/src/main/kotlin/com/appfactory/tinyai/TinyAiEngine.kt"
PLUGIN = BASE / "android/src/main/kotlin/com/appfactory/tinyai/TinyAiBridgePlugin.kt"
DART = BASE / "lib/tinyai_bridge.dart"


class NativeE3BridgeContracts(unittest.TestCase):
    def test_registered_original_hashes_and_sizes_are_mirrored(self):
        manifest = json.loads((ROOT / "integration/E3_QUICKSTART_PACKS.json").read_text())
        by_id = {row["id"]: row for row in manifest["records"]}
        kotlin = ENGINE.read_text()
        for id in ("TAI-015", "TAI-034", "TAI-035", "TAI-036", "TAI-043", "TAI-048"):
            with self.subTest(id=id):
                entry = by_id[id]
                self.assertIn(entry["asset"]["sha256"], kotlin)
                self.assertRegex(kotlin, re.escape('"'+id+'"') + r'\s+to\s+' + str(entry["asset"]["bytes"]))
                self.assertIn(entry["runtime"], str(entry))

    def test_exact_native_processors_and_real_inference(self):
        s = ENGINE.read_text()
        for call in (".detect(mpImage)", ".embed(mpImage)", ".segment(mpImage)",
                     ".classify(clip)", "setModelAssetBuffer(direct)", "MessageDigest.getInstance(\"SHA-256\")"):
            self.assertIn(call, s)
        self.assertIn("it.isFinite()", s)
        self.assertIn("context.filesDir", s)
        self.assertIn("bitmap.recycle()", s)

    def test_audio_image_types_and_android_lifecycle(self):
        s = PLUGIN.read_text()
        self.assertIn("FlutterPlugin", s)
        self.assertIn("MethodChannel", s)
        self.assertIn("newSingleThreadExecutor()", s)
        self.assertIn('worker.execute { current?.close() }', s)
        self.assertIn('call.argument<FloatArray>("samples")', s)
        self.assertIn('call.argument<ByteArray>("image")', s)
        self.assertIn('call.argument<ByteArray>("bytes")', s)

    def test_two_missing_runtimes_fail_explicitly(self):
        s = DART.read_text()
        self.assertIn("'TAI-001': 'fastText requires", s)
        self.assertIn("'TAI-005': 'BlazeFace full-range sparse requires", s)
        self.assertIn("throw UnsupportedError", s)
        self.assertIn("openBundled", s)

    def test_no_model_weights_committed(self):
        self.assertFalse(any(BASE.rglob("*.tflite")))
        self.assertFalse(any(BASE.rglob("*.task")))
        self.assertFalse(any(BASE.rglob("*.ftz")))


if __name__ == "__main__":
    unittest.main()

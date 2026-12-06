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
        self.assertIn("current?.close()", s)
        self.assertIn("oldLite?.close()", s)
        self.assertIn('call.argument<FloatArray>("samples")', s)
        self.assertIn('call.argument<ByteArray>("image")', s)
        self.assertIn('call.argument<ByteArray>("bytes")', s)

    def test_two_missing_runtimes_fail_explicitly(self):
        s = DART.read_text()
        self.assertIn("'TAI-001': 'fastText requires", s)
        self.assertIn("'TAI-005': 'BlazeFace full-range sparse requires", s)
        self.assertIn("throw UnsupportedError", s)
        self.assertIn("openBundled", s)

    def test_two_more_real_litert_adapters(self):
        kotlin = (BASE / "android/src/main/kotlin/com/appfactory/tinyai/TinyAiLiteEngine.kt").read_text()
        dart = DART.read_text()
        bridge = PLUGIN.read_text()
        registry = {m["id"]: m for m in
                    json.loads((ROOT / "registry/MODELS.json").read_text())["models"]}
        for mid in ("TAI-003", "TAI-008", "TAI-044", "TAI-047"):
            model = registry[mid]
            self.assertEqual(model["evidence_level"], "E3")
            self.assertIn(model["source_assets"][0]["sha256"], kotlin)
            self.assertIn("'" + mid + "'", dart)
            self.assertIn(mid, kotlin)
        for keyword in ("Interpreter(direct", "active.run(input, output)",
                        "ByteBuffer.allocateDirect", "resizeWithPad",
                        "cropAndResize", "MessageDigest.getInstance"):
            self.assertIn(keyword, kotlin)
        self.assertIn("lite.openBytes(id, data)", bridge)
        self.assertIn("lite.inferImage(image)", bridge)
        self.assertIn("org.tensorflow:tensorflow-lite:2.16.1",
                      (BASE / "android/build.gradle").read_text())

    def test_litert_pack_integrity_is_not_implicit_e4(self):
        script = (ROOT / "scripts/prepare_e3_litert_pack.py").read_text()
        self.assertIn("checked_bytes", script)
        self.assertIn("build_from_catalog", script)
        self.assertIn("POSE_SHA", script)
        self.assertNotIn("evidence_level'] = 'E4'", script)

    def test_original_two_stage_style_transfer_adapter(self):
        registry = json.loads((ROOT / "registry/MODELS.json").read_text())
        model = next(m for m in registry["models"] if m["id"] == "TAI-052")
        self.assertEqual(model["evidence_level"], "E3")
        code = (BASE / "android/src/main/kotlin/com/appfactory/tinyai/TinyAiStyleEngine.kt").read_text()
        dart = DART.read_text()
        bridge = PLUGIN.read_text()
        for asset in model["source_assets"]:
            self.assertIn(asset["sha256"], code)
            self.assertIn(str(asset["bytes"]), code)
        for signature in ("pred.run(styleInput, bottle)", "trans.runForMultipleInputsOutputs",
                          "ByteBuffer.allocateDirect", "Bitmap.CompressFormat.PNG"):
            self.assertIn(signature, code)
        for method in ("openStyleTransfer", "Future<Uint8List> stylize"):
            self.assertIn(method, dart)
        self.assertIn('style.stylize(content, styleImage)', bridge)
        self.assertIn('style.open(prediction, transfer)', bridge)
        source = (ROOT / "scripts/prepare_e3_style_pack.py").read_text()
        self.assertIn('source bytes changed', source)

    def test_no_model_weights_committed(self):
        self.assertFalse(any(BASE.rglob("*.tflite")))
        self.assertFalse(any(BASE.rglob("*.task")))
        self.assertFalse(any(BASE.rglob("*.ftz")))


if __name__ == "__main__":
    unittest.main()

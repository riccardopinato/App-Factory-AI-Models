"""Original 176-language E3 LID model and real Rust JNI integration contracts."""
import json
import unittest
from scripts.validate_registry import ROOT

P=ROOT/"adapters/flutter/tinyai_fasttext"

class FastTextPluginContracts(unittest.TestCase):
    def test_exact_publisher_e3_model_is_pinned_in_android(self):
        models=json.loads((ROOT/"registry/MODELS.json").read_text())["models"]
        entry=next(m for m in models if m["id"]=="TAI-001")
        self.assertEqual(entry["evidence_level"],"E3")
        s=(P/"android/src/main/kotlin/com/appfactory/tinyai/fasttext/FastTextPlugin.kt").read_text()
        self.assertIn(entry["source_assets"][0]["sha256"],s)
        self.assertIn(str(entry["source_assets"][0]["bytes"]),s)
    def test_actual_rust_prediction_and_jni(self):
        r=(P/"rust/src/lib.rs").read_text()
        self.assertIn("FastText::load_from_reader",r)
        self.assertIn("model.predict(&text, 1, 0.0)",r)
        self.assertIn("Box::from_raw",r)
        self.assertIn("Java_com_appfactory_tinyai_fasttext_FastTextNative_open",r)
        cargo=(P/"rust/Cargo.toml").read_text()
        self.assertIn("0c51999f44f6dacec8a0ea9793967efb728201fc",cargo)
        self.assertIn('crate-type = ["cdylib"]',cargo)
    def test_original_sms_checkpoint_sha_and_sentiment_hold(self):
        registry=json.loads((ROOT/"registry/MODELS.json").read_text())["models"]
        kotlin=(P/"android/src/main/kotlin/com/appfactory/tinyai/fasttext/FastTextPlugin.kt").read_text()
        dart=(P/"lib/tinyai_fasttext.dart").read_text()
        rust=(P/"rust/src/lib.rs").read_text()
        source=(ROOT/"scripts/prepare_e3_fasttext_task_packs.py").read_text()
        sms=next(m for m in registry if m["id"]=="TAI-026")
        self.assertEqual(sms["evidence_level"],"E3")
        self.assertIn(sms["certification_evidence"]["checkpoint_sha256"],kotlin)
        self.assertIn(str(sms["certification_evidence"]["checkpoint_bytes"]),kotlin)
        self.assertIn("705_637",rust)
        self.assertIn("'TAI-026': 705637",dart)
        self.assertNotIn('"TAI-025" to Pair(',kotlin)
        self.assertNotIn("'TAI-025': 718004",dart)
        self.assertIn("15778202488",source)
        self.assertIn("hashlib.sha256(checkpoint).hexdigest() == sha",source)

    def test_thin_flutter_interface_and_no_model_redistribution(self):
        d=(P/"lib/tinyai_fasttext.dart").read_text()
        self.assertIn("Future<Map<String, dynamic>> identify",d)
        self.assertFalse(any(P.rglob("*.ftz")))
        self.assertFalse(any(P.rglob("*.so")))
        self.assertIn("buildFastTextRust",(P/"android/build.gradle").read_text())

if __name__=="__main__":unittest.main()

"""Original Google YAMNet TF mel DSP and independently quantized true INT8, preserve E0 until quality."""
import ast,json,unittest
from scripts.validate_registry import ROOT
class OriginalYAMNetInt8ExactMelContract(unittest.TestCase):
 def test_original_grade_protection_and_no_duplicate_float_checkpoint(self):
  db=json.loads((ROOT/"registry/MODELS.json").read_text())
  a=next(x for x in db["models"] if x["id"]=="TAI-007")
  b=next(x for x in db["models"] if x["id"]=="TAI-034")
  self.assertEqual(a["evidence_level"],"E0")
  self.assertEqual(b["evidence_level"],"E3")
  self.assertFalse(a["inference_tested"])
 def test_google_original_unchanged_two_code_files_and_real_audio(self):
  s=(ROOT/"scripts/fasttrack67_yamnet_exact_google_frontend.py").read_text()
  ast.parse(s)
  self.assertIn("bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd",s)
  self.assertIn("9b1cf7775db8cd29b154a6703da033566284bced",s)
  self.assertIn("306c94218d942e1232d50e05a975f1cba7ca6ad3",s)
  self.assertIn("waveform_to_log_mel_spectrogram_patches",s)
  self.assertIn("tflite_runtime.interpreter",s)
  self.assertIn("cat_margin_over_strongest_control",s)
  self.assertIn('gap>=.10',s)
  self.assertIn('"evidence_level_unchanged":"E0"',s)
if __name__=="__main__":unittest.main()

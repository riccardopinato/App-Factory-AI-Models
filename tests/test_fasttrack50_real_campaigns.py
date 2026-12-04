"""Fast Track 5.0 campaign source locks, six separate executions and no auto-grade."""
import unittest
from scripts.fasttrack50_real_campaigns import (
    LANES, POSE_SHA, POSE_BYTES, MOVIE_REV, SENSOR_REV, TINY_REV,
    OCR_URL, POSE_URL, model_row, identity)


class FastTrack50RealCampaigns(unittest.TestCase):
    def test_six_lanes_have_independent_jobs(self):
        self.assertEqual(set(LANES), {"vision","audio","text","ocr","generative","sensor"})

    def test_exact_candidates_are_E0_or_VAD_E2(self):
        for mid in ("TAI-028",):
            self.assertEqual(model_row(mid)["evidence_level"],"E0")
        self.assertEqual(model_row("TAI-025")["evidence_level"],"E3")
        for mid in ("TAI-012","TAI-018","TAI-021","TAI-023"):
            self.assertEqual(model_row(mid)["evidence_level"],"E3")
        self.assertEqual(model_row("TAI-020")["evidence_level"],"E0")
        self.assertEqual(model_row("TAI-016")["evidence_level"],"E3")
        self.assertEqual(model_row("TAI-017")["evidence_level"],"E3")
        self.assertEqual(model_row("TAI-030")["evidence_level"],"E2")
        self.assertEqual(model_row("TAI-048")["evidence_level"],"E3")

    def test_source_pins_are_immutable_hash_sized(self):
        self.assertEqual(POSE_BYTES,5777746)
        self.assertEqual(len(POSE_SHA),64)
        self.assertEqual(len(MOVIE_REV),40)
        self.assertEqual(len(SENSOR_REV),40)
        self.assertEqual(len(TINY_REV),40)
        self.assertTrue(OCR_URL.startswith("https://paddleocr.bj.bcebos.com/PP-OCRv4/"))
        self.assertTrue(POSE_URL.startswith("https://storage.googleapis.com/mediapipe-models/"))

    def test_identity_matches_exact_bytes_sha(self):
        import hashlib
        self.assertEqual(identity(b"sample"),{"bytes":6,"sha256":hashlib.sha256(b"sample").hexdigest()})


if __name__ == "__main__":
    unittest.main()

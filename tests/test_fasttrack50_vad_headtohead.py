"""Offline regression for FastTrack 5.0 VAD head-to-head scoring."""
import unittest
from scripts.fasttrack50_vad_headtohead import score_predictions, SILERO_SHA, SILERO_BYTES


class TestVadHeadToHead(unittest.TestCase):
    def test_scoring_preserves_disagreements(self):
        rows = [
            {"clip":"yes.wav","gain":1.0,"expected_speech":True,
             "silero":{"triggered":True},"microwakeword":{"triggered":False}},
            {"clip":"silence.wav","gain":1.0,"expected_speech":False,
             "silero":{"triggered":False},"microwakeword":{"triggered":True}},
        ]
        outcome = score_predictions(rows)
        self.assertEqual(outcome["count"], 2)
        self.assertEqual(outcome["error_counts"], {"silero":0,"microwakeword":2})
        self.assertEqual(outcome["errors"]["microwakeword"][0]["clip"],"yes.wav")

    def test_no_empty_dataset_pass(self):
        with self.assertRaises(ValueError):
            score_predictions([])

    def test_model_source_pinned(self):
        self.assertEqual(len(SILERO_SHA),64)
        self.assertEqual(SILERO_BYTES,2204103)

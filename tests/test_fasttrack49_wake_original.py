"""Regression gates for source-pinned wakeword evaluation and honest E2 VAD hold."""
import unittest
from scripts.fasttrack49_wake_original_frontend import (
    NAMES, EXPECTED_DATASET_REVISIONS, EXPECTED_POSITIVE_SHA,
    SOURCE_COMMIT, WAV_SHA)


class WakeOriginalFrontendTests(unittest.TestCase):
    def test_exact_frozen_four_models(self):
        self.assertEqual(set(NAMES),{"TAI-029","TAI-030","TAI-031","TAI-032"})
        self.assertEqual(len(SOURCE_COMMIT),40)

    def test_all_wake_positives_pinned_by_commit_and_sha(self):
        self.assertEqual(set(EXPECTED_DATASET_REVISIONS),{"TAI-029","TAI-031","TAI-032"})
        self.assertEqual(set(EXPECTED_POSITIVE_SHA),set(EXPECTED_DATASET_REVISIONS))
        for model_id,revision in EXPECTED_DATASET_REVISIONS.items():
            self.assertRegex(revision,r"^[a-f0-9]{40}$")
            pinned=EXPECTED_POSITIVE_SHA[model_id]
            self.assertEqual(len(pinned),3)
            for path,digest in pinned.items():
                self.assertTrue(path.startswith("train/edge-tts-"))
                self.assertTrue(path.endswith(".wav"))
                self.assertRegex(digest,r"^[a-f0-9]{64}$")

    def test_tflm_original_real_audio_negatives_pinned(self):
        self.assertEqual(set(WAV_SHA),{"yes_1000ms.wav","no_1000ms.wav","silence_1000ms.wav"})
        for digest in WAV_SHA.values():
            self.assertRegex(digest,r"^[a-f0-9]{64}$")

    def test_vad_is_not_misclassified_as_wakeword(self):
        self.assertIsNone(NAMES["TAI-030"][1])
        self.assertNotIn("TAI-030",EXPECTED_DATASET_REVISIONS)


if __name__=="__main__":
    unittest.main()

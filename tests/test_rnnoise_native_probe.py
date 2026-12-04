"""Offline regression checks for original RNNoise native probe boundaries."""
import hashlib
import unittest
from scripts.rnnoise_native_probe import FRAME_SIZE, pcm, stats


class RNNoiseNativeProbeTests(unittest.TestCase):
    def test_synthetic_input_is_deterministic(self):
        for kind in ("mixed", "noise_only"):
            a = pcm(duration_frames=8, mode=kind)
            b = pcm(duration_frames=8, mode=kind)
            self.assertEqual(hashlib.sha256(a).digest(), hashlib.sha256(b).digest())
            self.assertEqual(len(a), 8 * FRAME_SIZE * 2)

    def test_distinct_positive_negative_probes(self):
        speech = pcm(duration_frames=8, mode="mixed")
        noise = pcm(duration_frames=8, mode="noise_only")
        self.assertNotEqual(speech, noise)
        self.assertEqual(stats(speech)["samples"], 8 * FRAME_SIZE)
        self.assertGreater(stats(speech)["rms"], stats(noise)["rms"])

    def test_not_a_real_speech_quality_claim(self):
        from scripts import rnnoise_native_probe
        self.assertEqual(rnnoise_native_probe.SAMPLE_RATE, 48000)
        self.assertEqual(len(rnnoise_native_probe.SOURCE_SHA), 40)
        self.assertEqual(len(rnnoise_native_probe.MODEL_ARCHIVE_SHA), 64)


if __name__ == "__main__":
    unittest.main()

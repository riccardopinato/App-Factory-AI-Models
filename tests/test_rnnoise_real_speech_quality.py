"""Real-speech independent evaluation metric regression."""
import unittest
try:
    import numpy as np
    from scripts.rnnoise_real_speech_quality import match_latency, si_sdr_db
except ImportError:
    np = None


@unittest.skipIf(np is None, "optional numpy/scipy only installed in the real-inference lane")
class RNNoiseRecordedSpeechQualityTests(unittest.TestCase):
    def test_quality_delta_detects_improvement(self):
        clean=np.sin(np.linspace(0,100,4800))
        rng=np.random.default_rng(42)
        noisy=clean+rng.normal(0,.35,len(clean))
        improved=clean+rng.normal(0,.035,len(clean))
        self.assertGreater(si_sdr_db(improved,clean)-si_sdr_db(noisy,clean),10)

    def test_shift_recovers_alignment_without_changing_reference(self):
        clean=np.random.default_rng(100).normal(0,.15,5000)
        shifted=np.concatenate([np.zeros(53),clean])[:len(clean)]
        out,reference,lag=match_latency(shifted,clean)
        self.assertEqual(lag,53)
        self.assertEqual(len(out),len(reference))
        self.assertLess(float(np.max(np.abs(out-reference))),1e-12)

    def test_silence_not_falsely_scored(self):
        with self.assertRaises(ValueError):
            si_sdr_db(np.ones(100),np.zeros(100))


if __name__=="__main__":
    unittest.main()

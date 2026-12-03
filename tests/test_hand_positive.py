import unittest
from scripts.hand_landmarker_probe import SOURCE,POSITIVE_IMAGE,MAX_IMAGE_BYTES

class HandPositiveFixtureGates(unittest.TestCase):
    def test_only_google_source_domains(self):
        self.assertTrue(SOURCE.startswith("https://storage.googleapis.com/mediapipe-models/"))
        self.assertEqual(POSITIVE_IMAGE,"https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg")
    def test_bounded_fixture(self):
        self.assertEqual(MAX_IMAGE_BYTES,3000000)

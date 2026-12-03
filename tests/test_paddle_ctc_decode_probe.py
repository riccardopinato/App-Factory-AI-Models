import unittest
from scripts.paddle_ctc_decode_probe import normalize,CASES
class CTCDecodeFixtures(unittest.TestCase):
    def test_normalization_and_fixed_cases(self):
        self.assertEqual(normalize("HELLO 123"),"hello123")
        self.assertEqual(normalize("WORLD DAYS"),"worlddays")
        self.assertEqual(len(CASES),4)
        self.assertEqual(len(set(CASES)),4)

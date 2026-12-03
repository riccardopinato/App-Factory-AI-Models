import unittest

from scripts.fasttext_lid_smoke import CASES, MODEL_URL, MAX_BYTES


class FastTextSourceTests(unittest.TestCase):
    def test_upstream_source_fixed(self):
        self.assertEqual(MODEL_URL, "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz")

    def test_source_limit_strict(self):
        self.assertEqual(MAX_BYTES, 10_000_000)

    def test_language_samples_are_diverse(self):
        self.assertEqual({x for x, _ in CASES}, {"it", "en", "fr", "es"})


if __name__ == "__main__":
    unittest.main()

import hashlib
import unittest
from scripts.fetch_source_pack import SourceMismatch, source_url, verify_git_blob


class SourceFetchTests(unittest.TestCase):
    def test_pinned_git_blob(self):
        data = b"reproducible tiny fixture"
        actual = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\x00" + data).hexdigest()
        self.assertEqual(verify_git_blob(data, actual, len(data)), hashlib.sha256(data).hexdigest())

    def test_corruption_rejected(self):
        with self.assertRaises(SourceMismatch):
            verify_git_blob(b"tampered", "0" * 40, 8)

    def test_unpinned_url_rejected(self):
        with self.assertRaises(SourceMismatch):
            source_url("tensorflow/tflite-micro", "main", "file.tflite")

    def test_path_escape_rejected(self):
        with self.assertRaises(SourceMismatch):
            source_url("tensorflow/tflite-micro", "a" * 40, "../secret")

    def test_url_fixed_to_source_revision(self):
        url = source_url("tensorflow/tflite-micro", "a" * 40, "foo/bar.tflite")
        self.assertEqual(url, "https://raw.githubusercontent.com/tensorflow/tflite-micro/" + "a" * 40 + "/foo/bar.tflite")


if __name__ == "__main__":
    unittest.main()

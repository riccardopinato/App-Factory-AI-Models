import io
import tarfile
import tempfile
from pathlib import Path
import unittest
from scripts.paddle_ocr_cpu_infer import CASES,guarded_extract

def source_blob(name="foo/inference.json",content=b"{}"):
    b=io.BytesIO()
    with tarfile.open(fileobj=b,mode="w") as archive:
        for file in (name,"foo/inference.pdiparams"):
            data=content
            item=tarfile.TarInfo(file)
            item.size=len(data)
            archive.addfile(item,io.BytesIO(data))
    return b.getvalue()

class PaddleInferenceContracts(unittest.TestCase):
    def test_detector_and_english_recognition_sizes(self):
        self.assertEqual(CASES["TAI-027"]["expected_unpacked"],4923617)
        self.assertEqual(CASES["TAI-037"]["expected_unpacked"],7826541)
    def test_staged_safe_json_model(self):
        data=source_blob()
        members=[{"path":"foo/inference.json","bytes":2},{"path":"foo/inference.pdiparams","bytes":2}]
        with tempfile.TemporaryDirectory() as root:
            a,b=guarded_extract(data,members,root)
            self.assertEqual(a.name,"inference.json")
            self.assertEqual(b.name,"inference.pdiparams")
    def test_reject_path_escape(self):
        data=source_blob("../leak/inference.json")
        members=[{"path":"../leak/inference.json","bytes":2},{"path":"foo/inference.pdiparams","bytes":2}]
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                guarded_extract(data,members,root)

import json
import io
import tarfile
import unittest
from scripts.paddle_ocr_pack_probe import inspect_archive,URLS,SOURCE_COMMIT
from scripts.validate_registry import ROOT

class PaddleOCRSourceGuards(unittest.TestCase):
    def test_strict_official_sources(self):
        self.assertIn("paddle-model-ecology.bj.bcebos.com",URLS["TAI-027"])
        self.assertIn("en_PP-OCRv4_mobile_rec_infer.tar",URLS["TAI-037"])
        self.assertEqual(len(SOURCE_COMMIT),40)

    def test_archive_simple(self):
        buf=io.BytesIO()
        with tarfile.open(fileobj=buf,mode="w") as tar:
            data=b"tinyAI"
            item=tarfile.TarInfo("model/inference.json")
            item.size=len(data)
            tar.addfile(item,io.BytesIO(data))
        self.assertEqual(inspect_archive(buf.getvalue()),[{"path":"model/inference.json","bytes":6}])

    def test_append_only_specific_english_variant(self):
        db=json.loads((ROOT/"registry/MODELS.json").read_text())
        r={m["id"]:m for m in db["models"]}
        self.assertEqual(r["TAI-037"]["evidence_level"],"E3")
        self.assertEqual(r["TAI-037"]["parent_id"],"TAI-028")
        self.assertEqual(r["TAI-027"]["evidence_level"],"E3")
        self.assertEqual(r["TAI-027"]["pack_verified_bytes"],4_923_617)
        self.assertTrue(r["TAI-027"]["certification_scope"])
        self.assertTrue(r["TAI-027"]["certification_limits"])
        self.assertFalse(r["TAI-027"]["device_tested"])
        self.assertGreaterEqual(len(r), 37)
        self.assertTrue(all(f"TAI-{i:03d}" in r for i in range(1, 38)))
        self.assertEqual(r["TAI-009"]["catalog_status"],"hold")

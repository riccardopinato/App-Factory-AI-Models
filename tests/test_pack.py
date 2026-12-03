import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.pack_store import InvalidPack, install, read_manifest, verify_files
from scripts.validate_registry import ROOT, validate


class TinyAITest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "weights.bin").write_bytes(b"tiny model synthetic fixture")
        value = (self.source / "weights.bin").read_bytes()
        self.manifest = {
            "pack_id": "test-pack",
            "version": "1.0",
            "assets": [{
                "path": "weights.bin",
                "bytes": len(value),
                "sha256": hashlib.sha256(value).hexdigest(),
            }]
        }
        self.mfile = self.root / "pack.json"
        self.write_manifest()

    def write_manifest(self):
        self.mfile.write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_catalog_accepts_candidate_not_certification(self):
        catalog = json.loads((ROOT / "registry" / "MODELS.json").read_text())
        self.assertEqual(validate(catalog), [])
        self.assertGreaterEqual(len(catalog["models"]), 28)
        certified = [m for m in catalog["models"] if m["evidence_level"] in ("E3", "E4", "E5")]
        historical = {"TAI-001", "TAI-002", "TAI-004", "TAI-008", "TAI-015", "TAI-027", "TAI-034", "TAI-035", "TAI-036", "TAI-037"}
        self.assertTrue(historical <= {m["id"] for m in certified})
        self.assertIn("TAI-043", {m["id"] for m in certified})
        self.assertTrue(all(m["certification_scope"] and m["certification_limits"] for m in certified))
        self.assertTrue(all(m["device_tested"] is False for m in certified))
        self.assertTrue(all(m["consumer_integrated"] is False for m in certified))

    def test_synthetic_fixture_verify_and_activate(self):
        m = read_manifest(self.mfile)
        self.assertTrue(verify_files(m, self.source))
        target = install(self.mfile, self.source, self.root / "store")
        self.assertTrue((target / "weights.bin").exists())
        self.assertEqual(json.loads((self.root / "store/test-pack/active.json").read_text())["version"], "1.0")

    def test_corrupted_update_keeps_previous_active(self):
        install(self.mfile, self.source, self.root / "store")
        self.manifest["version"] = "2.0"
        self.write_manifest()
        (self.source / "weights.bin").write_bytes(b"tampered")
        with self.assertRaises(InvalidPack):
            install(self.mfile, self.source, self.root / "store")
        self.assertEqual(json.loads((self.root / "store/test-pack/active.json").read_text())["version"], "1.0")

    def test_path_escape_rejected(self):
        self.manifest["assets"][0]["path"] = "../outside.bin"
        self.write_manifest()
        with self.assertRaises(InvalidPack):
            read_manifest(self.mfile)

    def test_absolute_path_rejected(self):
        self.manifest["assets"][0]["path"] = "/etc/passwd"
        self.write_manifest()
        with self.assertRaises(InvalidPack):
            read_manifest(self.mfile)

    def test_maximum_is_strict(self):
        self.manifest["assets"][0]["bytes"] = 10_000_000
        self.write_manifest()
        with self.assertRaises(InvalidPack):
            read_manifest(self.mfile)

    def test_bad_digest_rejected(self):
        self.manifest["assets"][0]["sha256"] = "0" * 64
        self.write_manifest()
        with self.assertRaises(InvalidPack):
            verify_files(read_manifest(self.mfile), self.source)

    def test_duplicate_asset_rejected(self):
        self.manifest["assets"].append(self.manifest["assets"][0].copy())
        self.write_manifest()
        with self.assertRaises(InvalidPack):
            read_manifest(self.mfile)


if __name__ == "__main__":
    unittest.main()

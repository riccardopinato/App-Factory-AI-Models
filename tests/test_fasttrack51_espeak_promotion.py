"""TAI-041 genuine eSpeak NG E3 scoped donor; no Android or distribution clearance."""
import json
import unittest
from scripts.validate_registry import ROOT, validate

class EspeakBilingualE3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry=json.loads((ROOT/"registry/MODELS.json").read_text())
        cls.row=next(m for m in cls.registry["models"] if m["id"]=="TAI-041")

    def test_exact_publisher_source_and_compact_verified_pack(self):
        r=self.row
        self.assertEqual(r["evidence_level"],"E3")
        self.assertEqual(r["source_commit"],"ee9fa7cc4704d683020526f47a9655f14c8d5f4c")
        self.assertEqual(r["pack_verified_bytes"],1137357)
        self.assertEqual(r["pack_sha256"],"172befe915848678c98add08ba381f49f977bfdddac73b983df1213466b68968")
        self.assertTrue(r["inference_tested"])
        self.assertTrue(all(len(a["git_blob_sha"])==40 for a in r["source_assets"]))

    def test_restricted_release_scope(self):
        r=self.row
        self.assertIn("non-neural",r["certification_scope"])
        self.assertFalse(r["device_tested"])
        self.assertFalse(r["consumer_integrated"])
        self.assertNotEqual(r.get("commercial_rights",{}).get("review_status"),"approved_for_recorded_scope")
        self.assertEqual(r["certification_evidence"]["positive_cases"],4)
        self.assertEqual(r["certification_evidence"]["bit_identical_cases"],4)
        self.assertEqual(r["certification_evidence"]["source_pr_head_sha"],"770f16e23c15847cb1ed77f7a907656021e15718")

    def test_canonical_matrices_and_size_gate(self):
        self.assertFalse(validate(self.registry))
        m=json.loads((ROOT/"reports/FASTTRACK49_CERTIFICATION_MATRIX.json").read_text())
        f=json.loads((ROOT/"reports/FASTTRACK50_FUNCTIONAL_LANES.json").read_text())
        self.assertEqual(m["counts"]["E3"],40)
        self.assertEqual(m["counts"]["E0"],11)
        self.assertEqual(f["counts"],m["counts"])
        self.assertEqual(next(x for x in m["models"] if x["id"]=="TAI-041")["lane"],"quality")

if __name__=="__main__":unittest.main()

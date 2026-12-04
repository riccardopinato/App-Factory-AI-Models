"""TAI-038 original real-speech evidence and exact pack hard gate."""
import json
import re
import unittest
from scripts.validate_registry import ROOT,validate

RUN="https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47327305192"
HEAD="710a673e32dda143f9e08f148804a9ff90948328"
WEIGHTS="1ad07b428be34c74d9678d05b3c387b73ccf0e6203a1a5f9ce58689b30b303c8"
MANIFEST="da37ae05b70cf8842b0449cea06d7595e1d77b1d21f52f50d17fb824b25579cc"

class RNNoiseE3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry=json.loads((ROOT/"registry/MODELS.json").read_text())
        cls.row=next(m for m in cls.registry["models"] if m["id"]=="TAI-038")

    def test_exact_published_real_original_source_and_pack(self):
        x=self.row
        self.assertEqual(validate(self.registry),[])
        self.assertEqual(x["evidence_level"],"E3")
        self.assertEqual(x["source_commit"],"70f1d256acd4b34a572f999a05c87bf00b67730d")
        self.assertEqual(x["source_sha256"],"0a8755f8e2d834eff6a54714ecc7d75f9932e845df35f8b59bc52a7cfe6e8b37")
        self.assertEqual(x["source_assets"][0]["sha256"],WEIGHTS)
        self.assertEqual(x["pack_verified_bytes"],7339208)
        self.assertEqual(x["pack_sha256"],MANIFEST)
        self.assertLess(x["pack_verified_bytes"],10000000)
        self.assertTrue(x["inference_tested"])
        self.assertEqual(x["certification_evidence"]["source_pr_head_sha"],HEAD)
        self.assertEqual(x["certification_evidence"]["run_url"],RUN)

    def test_quality_and_permitted_scope_remain_exact(self):
        x=self.row
        e=x["certification_evidence"]
        self.assertEqual(e["distinct_real_speakers"],8)
        self.assertEqual(e["paired_quality_tests"],16)
        self.assertEqual(e["positive_si_sdr_improvements"],15)
        self.assertGreaterEqual(e["median_si_sdr_gain_db"],0.5)
        self.assertIn("E3 only:",x["certification_scope"])
        self.assertIn("synthetic",x["certification_limits"].lower())
        self.assertIn("Linux",x["certification_scope"])
        self.assertFalse(x["device_tested"])
        self.assertFalse(x["consumer_integrated"])
        self.assertEqual(x["license_status"],"unreviewed")
        self.assertEqual(x["catalog_status"],"candidate")
        self.assertFalse(e["commercial_rights_approved"])

    def test_original_cohort_not_bulk_promoted(self):
        counts={grade:sum(m["evidence_level"]==grade for m in self.registry["models"])
                for grade in ("E0","E1","E2","E3","E4","E5")}
        self.assertEqual(counts,{"E0":19,"E1":0,"E2":1,"E3":32,"E4":0,"E5":0})
        for mid in ("TAI-003","TAI-005","TAI-006","TAI-007","TAI-009",
                    "TAI-010","TAI-011","TAI-014","TAI-020","TAI-022",
                    "TAI-024","TAI-028","TAI-039","TAI-040","TAI-042",
                    "TAI-044","TAI-049","TAI-050","TAI-051"):
            self.assertEqual(next(m for m in self.registry["models"] if m["id"]==mid)["evidence_level"],"E0")

if __name__=="__main__":
    unittest.main()

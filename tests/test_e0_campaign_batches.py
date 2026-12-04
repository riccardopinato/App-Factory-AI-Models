"""Two ten-ID waves must never imply automatic E3 promotion."""
import unittest
from scripts.e0_campaign_batches import COHORT, NEXT_GATE, build, evaluate


class E0CampaignTests(unittest.TestCase):
    def test_exact_two_tens_and_disjoint(self):
        self.assertEqual(len(COHORT), 20)
        self.assertEqual(len(set(COHORT)), 20)
        self.assertEqual(set(COHORT), set(NEXT_GATE))
        self.assertEqual(len(COHORT[:10]), 10)
        self.assertEqual(len(COHORT[10:]), 10)
        self.assertFalse(set(COHORT[:10]) & set(COHORT[10:]))

    def test_no_inference_no_promotion(self):
        item = {"id": "TAI-003", "name": "x", "evidence_level": "E0",
                "catalog_status": "candidate", "source_commit": "a"*40,
                "source_assets": [{"bytes": 1}], "pack_verified_bytes": 1,
                "pack_sha256": "b"*64, "inference_tested": False}
        result = evaluate(item)
        self.assertEqual(result["disposition"], "HOLD_E3_NOT_PROVEN")
        item["evidence_level"] = "E3"
        with self.assertRaises(ValueError):
            evaluate(item)

    def test_fake_level_rejected_without_real_proof_record(self):
        item = {"id": "TAI-007", "name": "y", "evidence_level": "E3",
                "catalog_status": "candidate"}
        with self.assertRaises(ValueError):
            evaluate(item)

    def test_complete_two_batch_partition(self):
        data = {"models": [{"id": mid, "name": mid, "evidence_level": "E0",
                            "catalog_status": "hold"} for mid in COHORT]}
        a = build(data, 1)
        b = build(data, 2)
        self.assertEqual(a["counts"]["records"], 10)
        self.assertEqual(b["counts"]["records"], 10)
        self.assertEqual(a["counts"]["not_yet_E3"] + b["counts"]["not_yet_E3"], 20)
        self.assertEqual({x["id"] for x in a["models"] + b["models"]}, set(COHORT))

    def test_missing_entry_blocks(self):
        data = {"models": [{"id": mid, "name": mid, "evidence_level": "E0"}
                           for mid in COHORT[:-1]]}
        with self.assertRaises(ValueError):
            build(data, 1)


if __name__ == "__main__":
    unittest.main()

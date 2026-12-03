import copy
import json
import unittest
from scripts.validate_registry import ROOT,validate

class CommercialRightsReleaseGate(unittest.TestCase):
    def setUp(self):
        self.catalog=json.loads((ROOT/"registry/MODELS.json").read_text())
        self.model=next(m for m in self.catalog["models"] if m["id"]=="TAI-015")
        self.base=list(validate(self.catalog))
        self.assertEqual(self.base,[])

    def test_existing_research_models_do_not_require_rights_clearance(self):
        self.assertEqual(validate(self.catalog),[])

    def test_adopted_uncleared_model_is_rejected(self):
        self.model["catalog_status"]="adopted"
        self.assertTrue(any("rights review" in x for x in validate(self.catalog)))

    def test_consumer_integrated_uncleared_model_is_rejected(self):
        self.model["consumer_integrated"]=True
        self.assertTrue(any("rights review" in x for x in validate(self.catalog)))

    def test_wrong_digest_prevents_stale_review_reuse(self):
        self.model["catalog_status"]="adopted"
        self.model["commercial_rights"]={
            "review_status":"approved_for_recorded_scope",
            "approved_pack_sha256":"a"*64,
            "license_evidence_url":"https://example.org/license",
            "use_scope":"Example test release",
            "reviewed_at":"2026-12-03",
            "reviewer_note":"Manually checked",
        }
        self.assertTrue(any("exact verified model pack" in x for x in validate(self.catalog)))

    def test_scope_and_evidence_are_mandatory(self):
        self.model["catalog_status"]="adopted"
        self.model["commercial_rights"]={
            "review_status":"approved_for_recorded_scope",
            "approved_pack_sha256":self.model["pack_sha256"],
            "reviewed_at":"2026-12-03",
        }
        result=validate(self.catalog)
        self.assertTrue(any("provenance URL" in x for x in result))
        self.assertTrue(any("distribution/use scope" in x for x in result))
        self.assertTrue(any("acknowledgment" in x for x in result))

    def test_complete_record_validates_schema_not_legal_opinion(self):
        self.model["catalog_status"]="adopted"
        self.model["commercial_rights"]={
            "review_status":"approved_for_recorded_scope",
            "approved_pack_sha256":self.model["pack_sha256"],
            "license_evidence_url":"https://example.org/license",
            "use_scope":"Narrow intended use, subject to independent review",
            "reviewed_at":"2026-12-03",
            "reviewer_note":"Example record only, no license automatically granted",
        }
        self.assertEqual(validate(self.catalog),[])

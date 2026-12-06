"""FastTrack 7.0: source intake + genuine CPU probes, never E3 from smoke tests."""
import ast
import json
import unittest
from pathlib import Path
from scripts.validate_registry import ROOT
from scripts.fasttrack70_source_discovery import validate_document

class FastTrack70Contracts(unittest.TestCase):
    def test_exact_frozen_twenty_sources(self):
        manifest=json.loads((ROOT/"research/fasttrack70_coral_candidates.json").read_text())
        rows=validate_document(manifest)
        self.assertEqual(len(rows),20)
        self.assertEqual(sum(r["selected_for_cpu_probe"] for r in rows),5)
        self.assertTrue(all(r["source_bytes"]<10_000_000 for r in rows))
        self.assertTrue(all(not r["e3_admission"] for r in rows))

    def test_all_five_runtime_candidates_are_source_separate(self):
        manifest=json.loads((ROOT/"research/fasttrack70_coral_candidates.json").read_text())
        rows=manifest["records"]
        chosen=[r for r in rows if r["selected_for_cpu_probe"]]
        self.assertEqual(len(set(r["source_git_blob_sha1"] for r in chosen)),5)
        self.assertTrue(all(r["category"]=="image-classification" for r in chosen))

    def test_source_discovery_does_not_certify_from_github_listings(self):
        s=(ROOT/"scripts/fasttrack70_source_discovery.py").read_text()
        ast.parse(s)
        self.assertIn('"quality_pass":False',s)
        self.assertIn('"e3_promoted":False',s)
        self.assertIn('CAP=10_000_000',s)

    def test_cpu_smoke_does_not_automatically_certify(self):
        s=(ROOT/"scripts/fasttrack70_coral_cpu.py").read_text()
        ast.parse(s)
        self.assertIn('"quality_gate_pass":False',s)
        self.assertIn('"e3_promoted":False',s)
        self.assertIn('git_blob(data)',s)
        self.assertIn('it.invoke()',s)
        self.assertIn('heldout_independent_corpus',s)

    def test_existing_catalog_levels_immutable(self):
        catalog=json.loads((ROOT/"registry/MODELS.json").read_text())
        self.assertEqual(len(catalog["models"]),52)
        self.assertEqual(sum(x["evidence_level"]=="E3" for x in catalog["models"]),40)
        self.assertEqual(sum(x["evidence_level"]=="E2" for x in catalog["models"]),1)

if __name__=="__main__":unittest.main()

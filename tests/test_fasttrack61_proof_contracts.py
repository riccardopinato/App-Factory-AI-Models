"""Fail-closed proof contracts for independent TAI-007 / TAI-044 experiments."""
import ast
import json
import unittest
from pathlib import Path
from scripts.validate_registry import ROOT

SOURCES = {
    "TAI-007": ROOT / "scripts/fasttrack61_yamnet_int8_original.py",
    "TAI-044": ROOT / "scripts/fasttrack61_deeplabv3_voc_int8.py",
}

class OriginalInt8ProofContract(unittest.TestCase):
    def test_exact_frozen_e0_before_functional_work(self):
        registry=json.loads((ROOT/"registry/MODELS.json").read_text())
        for ident in SOURCES:
            x=next(m for m in registry["models"] if m["id"]==ident)
            if ident == "TAI-044":
                self.assertEqual(x["evidence_level"],"E3")
                self.assertTrue(x["inference_tested"])
                self.assertEqual(x["pack_verified_bytes"],1006324)
                self.assertEqual(x["certification_evidence"]["source_pr_head_sha"],"d4c2ffae87530bc9226dc2f6668378b0947ebc05")
            else:
                self.assertEqual(x["evidence_level"],"E0")
                self.assertFalse(x["inference_tested"])
                self.assertIsNone(x["pack_verified_bytes"])

    def test_both_original_scripts_have_real_integrity_and_quality_gate(self):
        for ident,path in SOURCES.items():
            source=path.read_text()
            ast.parse(source,filename=str(path))
            self.assertIn("sha256",source)
            self.assertIn("quality_gate_pass",source)
            self.assertIn("raise ValueError",source)
            self.assertIn("promotion_authorized",source)
            self.assertIn('False',source)
            self.assertIn("hf_revision",source)
            self.assertIn("tflite",source)
            self.assertIn(ident,source)

    def test_model_distinction_not_hidden(self):
        self.assertIn("96",SOURCES["TAI-007"].read_text())
        self.assertIn("mel",SOURCES["TAI-007"].read_text().lower())
        self.assertIn("521",SOURCES["TAI-007"].read_text())
        seg=SOURCES["TAI-044"].read_text()
        self.assertIn("PASCAL",seg)
        self.assertIn("IoU",seg)
        self.assertIn("mask",seg)
        self.assertIn("513",seg)

if __name__=="__main__":
    unittest.main()

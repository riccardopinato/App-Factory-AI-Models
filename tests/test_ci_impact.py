import unittest

from scripts.ci_impact import calculate, record_changes, split_jobs, JOBS


class IncrementalEvidenceTests(unittest.TestCase):
    def test_docs_only_never_rechecks_certified(self):
        old = {"models": [{"id": "TAI-002", "source_commit": "a" * 40}]}
        result, ids = calculate({"README.md"}, old, old, "jobs:\n  fasttrack43-silero-onnx:\n    runs-on: ubuntu-latest\n", "jobs:\n  fasttrack43-silero-onnx:\n    runs-on: ubuntu-latest\n")
        self.assertFalse(any(result.values()))
        self.assertEqual(ids, [])

    def test_new_E0_only_does_not_trigger_existing_jobs(self):
        old = {"models": [{"id": "TAI-001", "source_sha256": "a"*64}]}
        new = {"models": [*old["models"], {"id": "TAI-999", "evidence_level": "E0"}]}
        result, changed = calculate({"registry/MODELS.json"}, old, new, "", "")
        self.assertEqual(changed, ["TAI-999"])
        self.assertFalse(any(result.values()))

    def test_changed_source_shares_only_a_relevant_job(self):
        old = {"models": [{"id": "TAI-002", "source_commit": "a"*40}]}
        new = {"models": [{"id": "TAI-002", "source_commit": "b"*40}]}
        result, ids = calculate({"registry/MODELS.json"}, old, new, "", "")
        self.assertEqual(ids, ["TAI-002"])
        self.assertTrue(result["fasttrack43-silero-onnx"])
        self.assertFalse(result["fasttrack43-model2vec"])

    def test_shared_pack_script_rechecks_every_model(self):
        result, _ = calculate({"scripts/pack_store.py"}, None, None, "", "")
        self.assertEqual(set(result), set(JOBS))
        self.assertTrue(all(result.values()))

    def test_declarative_job_gating_does_not_trigger_rerun(self):
        before = "jobs:\n  fasttrack43-model2vec:\n    runs-on: ubuntu-latest\n"
        after = "jobs:\n  fasttrack43-model2vec:\n    needs: impact\n    if: needs.impact.outputs.run_fasttrack43_model2vec == 'true'\n    runs-on: ubuntu-latest\n"
        self.assertEqual(split_jobs(before), split_jobs(after))
        result, _ = calculate({".github/workflows/tinyai-ci.yml"}, None, None, before, after)
        self.assertFalse(result["fasttrack43-model2vec"])

    def test_changed_model_job_runs_only_itself(self):
        before = "jobs:\n  fasttrack43-model2vec:\n    runs-on: ubuntu-latest\n"
        after = "jobs:\n  fasttrack43-model2vec:\n    runs-on: windows-latest\n"
        result, _ = calculate({".github/workflows/tinyai-ci.yml"}, None, None, before, after)
        self.assertTrue(result["fasttrack43-model2vec"])
        self.assertFalse(result["fasttrack43-silero-onnx"])

    def test_model_evidence_notes_only_no_inference_replay(self):
        old = {"models": [{"id":"TAI-001","evidence_level":"E2","source_sha256":"a"*64}]}
        new = {"models": [{"id":"TAI-001","evidence_level":"E3","source_sha256":"a"*64,
                           "test_evidence_url":"https://github.com/x"}]}
        result, ids = calculate({"registry/MODELS.json"}, old, new, "", "")
        self.assertEqual(ids, [])
        self.assertFalse(any(result.values()))
if __name__ == "__main__":
    unittest.main()

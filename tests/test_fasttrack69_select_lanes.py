"""FastTrack 6.9 selective lane scheduling. Stdlib, no model downloads."""
import unittest
from scripts.fasttrack69_select_lanes import LANES, select


class FastTrack69SelectionTest(unittest.TestCase):
    def test_docs_tests_registry_skip_both_expensive_lanes(self):
        lanes, _ = select(["docs/FASTTRACK68_TAI020_TAI007_RESULTS.md", "tests/test_fasttrack68_020_007_contracts.py", "registry/MODELS.json"])
        self.assertEqual(lanes, [])

    def test_tai007_change_only_tai007(self):
        self.assertEqual(select(["scripts/fasttrack68_tai007_reference_comparison.py"])[0], ["TAI-007"])

    def test_tai020_change_only_tai020(self):
        self.assertEqual(select(["scripts/fasttrack68_tai020_denoising.py"])[0], ["TAI-020"])

    def test_original_shared_frontend_scope(self):
        self.assertEqual(select(["scripts/fasttrack56_har_int8.py"])[0], ["TAI-020"])
        self.assertEqual(select(["scripts/fasttrack67_yamnet_exact_google_frontend.py"])[0], ["TAI-007"])

    def test_both_changed_runs_both_once(self):
        result, _ = select(["scripts/fasttrack68_tai007_reference_comparison.py", "scripts/fasttrack68_tai020_denoising.py",
                           "scripts/fasttrack68_tai007_reference_comparison.py"])
        self.assertEqual(result, list(LANES))

    def test_workflow_and_selector_force_both(self):
        for path in (".github/workflows/fasttrack68-tai020-tai007.yml", "scripts/fasttrack69_select_lanes.py"):
            self.assertEqual(select([path])[0], list(LANES))

    def test_unknown_executable_source_fails_safe(self):
        result, reasons = select(["scripts/some_new_shared_dsp.py"])
        self.assertEqual(result, list(LANES))
        self.assertTrue(all(reasons[m][0].startswith("unrecognized-source:") for m in LANES))

    def test_manual_can_target_one_or_all(self):
        self.assertEqual(select([], manual="TAI-020")[0], ["TAI-020"])
        self.assertEqual(select([], manual="tai-007")[0], ["TAI-007"])
        self.assertEqual(select([], manual="all")[0], list(LANES))

    def test_invalid_manual_fails_closed(self):
        for value in ("", "TAI-999", "TAI-020,TAI-007"):
            with self.assertRaises(ValueError):
                select([], manual=value)

    def test_empty_and_windows_paths(self):
        self.assertEqual(select([])[0], [])
        self.assertEqual(select(["scripts\\fasttrack68_tai020_denoising.py"])[0], ["TAI-020"])


if __name__ == "__main__":
    unittest.main()

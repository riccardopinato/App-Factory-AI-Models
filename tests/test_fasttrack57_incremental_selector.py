"""FastTrack 5.7: independent tests for incremental five-model scheduling."""
import unittest
from scripts.fasttrack57_select_models import MODELS,select_from_paths,select_manual

class FastTrack57IncrementalTests(unittest.TestCase):
 def test_each_model_specific_dependency(self):
  examples={
    "scripts/fasttrack56_tabular_real.py":["TAI-012","TAI-018"],
    "scripts/fasttrack56_har_int8.py":["TAI-020","TAI-023"],
    "scripts/fasttrack56_keyword_int8.py":["TAI-021"],
  }
  for path,expected in examples.items():
   with self.subTest(path=path):
    selected,provenance=select_from_paths([path])
    self.assertEqual(selected,expected)
    self.assertEqual(set(provenance),set(expected))
 def test_union_is_bounded_and_deduplicated(self):
  models,_=select_from_paths(["scripts/fasttrack56_tabular_real.py",
   "scripts/fasttrack56_keyword_int8.py",
   "scripts/fasttrack56_tabular_real.py"])
  self.assertEqual(models,["TAI-012","TAI-018","TAI-021"])
  self.assertEqual(len(models),len(set(models)))
 def test_docs_tests_and_catalog_do_not_retrain(self):
  models,_=select_from_paths(["docs/FASTTRACK56_FIVE_REAL_MODELS.md",
   "registry/MODELS.json","reports/FASTTRACK49_CERTIFICATION_MATRIX.json",
   "tests/test_fasttrack56_real_e3_scope.py","README.md"])
  self.assertEqual(models,[])
 def test_workflow_or_selection_contract_change_reruns_all(self):
  for change in (".github/workflows/fasttrack56-five-real-models.yml",
                 "scripts/fasttrack57_select_models.py"):
   with self.subTest(change=change):
    selected,_=select_from_paths([change])
    self.assertEqual(tuple(selected),MODELS)
 def test_unknown_source_is_conservative(self):
  selected,reasons=select_from_paths(["scripts/new_shared_preprocessing.py"])
  self.assertEqual(tuple(selected),MODELS)
  self.assertTrue(all(reasons[m][0].startswith("unrecognized:") for m in selected))
 def test_empty_diff_is_noop_not_certification(self):
  self.assertEqual(select_from_paths([]),([],{}))
 def test_manual_explicit_subset_and_all(self):
  self.assertEqual(select_manual("TAI-023,TAI-012")[0],["TAI-012","TAI-023"])
  self.assertEqual(tuple(select_manual("all")[0]),MODELS)
  self.assertEqual(tuple(select_manual("")[0]),MODELS)
 def test_invalid_manual_fails_before_scheduling(self):
  for value in ("TAI-999","TAI-012,TAI-012","TAI-012,TAI-999",","):
   with self.subTest(value=value),self.assertRaises(ValueError):
    select_manual(value)
 def test_normalize_windows_backslashes_and_ignore_duplicate(self):
  selected,_=select_from_paths(["scripts\\fasttrack56_keyword_int8.py",
                                  "scripts/fasttrack56_keyword_int8.py"])
  self.assertEqual(selected,["TAI-021"])

if __name__=="__main__":
 unittest.main()

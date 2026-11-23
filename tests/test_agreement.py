"""Output agreement: the number a Flash timing was missing for 47 jobs."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.bench import agreement


class Agreement(unittest.TestCase):
    def test_a_shared_prefix_is_agreement_and_a_divergence_is_not(self):
        same, prefix, n = agreement.compare([1, 2, 3, 4], [1, 2, 3, 4])
        self.assertEqual((same, prefix, n), (1.0, 1.0, 4))
        # Same tokens, different positions: the plain rate sees the match, the prefix does not.
        rate, prefix, n = agreement.compare([1, 9, 3, 4], [1, 2, 3, 4])
        self.assertEqual((rate, prefix, n), (0.75, 0.25, 4))

    def test_the_rate_is_pooled_over_tokens_not_averaged_over_cases(self):
        # A long answer carries more evidence than a short one: one perfect 100-token answer and one
        # 1-token miss is not a 50% engine.
        left = {"a": [1] * 100, "b": [7]}
        right = {"a": [1] * 100, "b": [8]}
        result = agreement.rate(left, right)
        self.assertEqual(result["tokens"], 101)
        self.assertAlmostEqual(result["agreement_rate"], 100 / 101)

    def test_cases_one_side_did_not_answer_are_left_out_rather_than_counted_as_misses(self):
        left = {"a": [1, 2], "b": [3, 4]}
        right = {"a": [1, 2], "c": [9]}
        result = agreement.rate(left, right)
        self.assertEqual(result["cases"], 1)
        self.assertEqual(result["agreement_rate"], 1.0)

    def test_the_garbled_output_this_was_built_for_scores_far_from_one(self):
        # The shape the audit found: correct-looking text that is not the model's step.
        reference = [2, 40948, 1235, 279, 1510, 698]
        garbled = [2, 11, 11, 279, 17, 17]
        rate, prefix, _ = agreement.compare(garbled, reference)
        self.assertAlmostEqual(rate, 2 / 6)
        self.assertAlmostEqual(prefix, 1 / 6)

    def test_no_overlap_is_reported_as_no_measurement_not_as_zero_agreement(self):
        self.assertIsNone(agreement.rate({"a": [1]}, {"b": [1]}))
        self.assertEqual(agreement.compare([], [1, 2]), (None, None, 0))

    def test_strata_alignment_needs_the_corpus_and_says_so_when_it_is_missing(self):
        # Alignment by record index alone would be a guess; the corpus supplies the case_id both
        # engines' rows use. Without it, report nothing.
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "http-matrix.json").write_text(json.dumps([{"account": {"records": [
                {"engine": [{"output_ids": [1, 2, 3]}]}]}}]))
            self.assertEqual(agreement.from_strata_receipt(root), {})
            (root / "corpus.jsonl").write_text(json.dumps({"case_id": "sg5-0"}) + "\n")
            self.assertEqual(agreement.from_strata_receipt(root), {"sg5-0": [1, 2, 3]})

    def test_a_prompt_snapshot_aligns_by_text_when_the_job_kept_no_corpus_rows(self):
        # A Strata job can keep `http-prompts.json` (the prompts as sent, no case_id) instead of
        # `corpus.jsonl`. The text is then the identity both sides share; the run's own corpus
        # supplies the case_id the results rows are keyed by.
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "http-matrix.json").write_text(json.dumps([{"account": {"records": [
                {"engine": [{"output_ids": [1, 2, 3]}]},
                {"engine": [{"output_ids": [4, 5]}]}]}}]))
            (root / "http-prompts.json").write_text(json.dumps({"cells": [
                [{"text": "first"}], [{"text": "second"}]]}))
            corpus = [{"case_id": "swe-0-0", "text": "first"}, {"case_id": "swe-1-0", "text": "second"}]
            self.assertEqual(agreement.from_strata_receipt(root), {},
                             "without the run's corpus there is no shared identity")
            self.assertEqual(agreement.from_strata_receipt(root, corpus=corpus),
                             {"swe-0-0": [1, 2, 3], "swe-1-0": [4, 5]})


if __name__ == "__main__":
    unittest.main()

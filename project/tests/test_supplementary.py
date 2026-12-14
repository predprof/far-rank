"""Pure-function checks for the supplementary tables: no model, no package."""

import numpy as np
import unittest

from project.evaluation import supplementary as S


class HolmTests(unittest.TestCase):
    def test_step_down_is_monotone_and_never_decreases_the_raw_p(self):
        raw = {"a": 0.001, "b": 0.01, "c": 0.5, "d": 0.5}
        adjusted = S.holm(raw)
        self.assertEqual(set(adjusted), set(raw))
        for key in raw:
            self.assertGreaterEqual(adjusted[key], raw[key] - 1e-12)
        # Sorted by raw p, each adjusted value is at least the previous one.
        ordered = sorted(adjusted, key=lambda k: raw[k])
        values = [adjusted[k] for k in ordered]
        self.assertEqual(values, sorted(values))

    def test_single_test_is_unadjusted(self):
        self.assertAlmostEqual(S.holm({"only": 0.03})["only"], 0.03)

    def test_adjustment_never_exceeds_one(self):
        raw = {"a": 0.9, "b": 0.9, "c": 0.9}
        adjusted = S.holm(raw)
        self.assertTrue(all(v <= 1.0 for v in adjusted.values()))


class SignFlipTests(unittest.TestCase):
    def test_a_clearly_nonzero_mean_gets_a_small_p(self):
        rng = np.random.default_rng(0)
        diff = rng.normal(0.2, 0.05, size=200)
        p = S.sign_flip_p(diff, np.random.default_rng(42))
        self.assertLess(p, 0.01)

    def test_a_symmetric_zero_mean_difference_gets_a_large_p(self):
        values = np.array([0.1, -0.1] * 100)
        p = S.sign_flip_p(values, np.random.default_rng(42))
        self.assertGreater(p, 0.5)

    def test_p_is_reproducible_for_a_fixed_seed(self):
        diff = np.linspace(-0.1, 0.3, 50)
        first = S.sign_flip_p(diff, np.random.default_rng(7))
        second = S.sign_flip_p(diff, np.random.default_rng(7))
        self.assertEqual(first, second)


class OracleAndSplitTests(unittest.TestCase):
    def test_oracle_caps_the_ideal_at_ten_even_with_more_targets(self):
        # 15 targets, all reachable: ideal and gain both use only the top 10
        # weights, so a user with more than ten targets does not get an
        # artificially deflated ceiling.
        targets = {f"A{i}" for i in range(15)}
        score = S.oracle_ndcg(targets, set(targets))
        self.assertAlmostEqual(score, 1.0)

    def test_oracle_is_zero_with_no_targets(self):
        self.assertEqual(S.oracle_ndcg(set(), {"A1", "A2"}), 0.0)

    def test_oracle_reflects_partial_reachability(self):
        targets = {"A1", "A2", "A3", "A4"}
        full = S.oracle_ndcg(targets, targets)
        partial = S.oracle_ndcg(targets, {"A1"})
        self.assertGreater(full, partial)
        self.assertGreater(partial, 0.0)

    def test_split_gain_sums_to_the_whole_ndcg_numerator(self):
        ranking = ["A1", "A2", "A3", "X", "X", "X", "X", "X", "X", "X"]
        targets = {"A1", "A2"}
        prior = {"A1"}
        weights = S.ndcg_weights(10)
        ideal = sum(S.ndcg_weights(len(targets)))
        repeat, new = S.split_gain(ranking, prior, targets, weights, ideal)
        whole = S.official_ndcg10(ranking, targets)
        self.assertAlmostEqual(repeat + new, whole)
        self.assertGreater(repeat, 0.0)
        self.assertGreater(new, 0.0)

    def test_split_gain_is_zero_with_no_targets(self):
        ranking = ["A1"] * 1 + ["X"] * 9
        self.assertEqual(S.split_gain(ranking, set(), set(), S.ndcg_weights(10), 0.0), (0.0, 0.0))


class EventCountingTests(unittest.TestCase):
    def test_excludes_non_buy_reconstructed_and_post_cutoff_rows(self):
        import csv
        import datetime
        import tempfile
        from pathlib import Path

        rows = [
            {"customerID": "u1", "ISIN": "A1", "transactionType": "Buy",
             "transactionID": "1", "timestamp": "2021-05-01"},
            {"customerID": "u1", "ISIN": "A1", "transactionType": "Buy",
             "transactionID": "-2", "timestamp": "2021-05-02"},  # reconstructed
            {"customerID": "u1", "ISIN": "A1", "transactionType": "Sell",
             "transactionID": "3", "timestamp": "2021-05-03"},  # not a Buy
            {"customerID": "u1", "ISIN": "A1", "transactionType": "Buy",
             "transactionID": "4", "timestamp": "2021-07-01"},  # post-cutoff
            {"customerID": "u1", "ISIN": "A2", "transactionType": "Buy",
             "transactionID": "5", "timestamp": "2021-05-04"},  # not eligible
            {"customerID": "u2", "ISIN": "A1", "transactionType": "Buy",
             "transactionID": "6", "timestamp": "2021-05-05"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "transactions.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            counts = S.read_pre_cutoff_buy_events(
                directory, datetime.date(2021, 6, 1), {"A1"})
        self.assertEqual(counts, {"u1": 1, "u2": 1})


if __name__ == "__main__":
    unittest.main()

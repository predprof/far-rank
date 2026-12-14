"""Pure-function checks for the review follow-up: no model, no package."""

import unittest

from project.evaluation import review_followup as R


class RepairValidityBreakdownTests(unittest.TestCase):
    def test_a_fallback_user_is_always_counted_as_recovered_regardless_of_scores(self):
        users = ["u1"]
        result = R.repair_validity_breakdown(
            users, fell_back={"u1": True},
            strict_orders={"u1": ["A"] * 10}, repair_orders={"u1": ["B"] * 10},
            scores_strict={"u1": 0.9}, scores_repair={"u1": 0.1})
        self.assertEqual(result, dict(recovered_from_fallback=1, valid_unchanged=0,
                                      valid_changed_improved_or_tied=0, valid_changed_degraded=0))

    def test_a_valid_unchanged_response_is_counted_once(self):
        same = ["A"] * 10
        result = R.repair_validity_breakdown(
            ["u1"], {"u1": False}, {"u1": same}, {"u1": list(same)},
            {"u1": 0.5}, {"u1": 0.5})
        self.assertEqual(result["valid_unchanged"], 1)
        self.assertEqual(sum(result.values()), 1)

    def test_a_valid_changed_response_that_ties_counts_as_improved_or_tied(self):
        result = R.repair_validity_breakdown(
            ["u1"], {"u1": False}, {"u1": ["A"] * 10}, {"u1": ["B"] * 10},
            {"u1": 0.5}, {"u1": 0.5})
        self.assertEqual(result["valid_changed_improved_or_tied"], 1)

    def test_a_valid_changed_response_that_scores_lower_is_degraded(self):
        result = R.repair_validity_breakdown(
            ["u1"], {"u1": False}, {"u1": ["A"] * 10}, {"u1": ["B"] * 10},
            {"u1": 0.8}, {"u1": 0.3})
        self.assertEqual(result["valid_changed_degraded"], 1)

    def test_the_four_groups_always_partition_every_user_exactly_once(self):
        users = [f"u{i}" for i in range(8)]
        fell_back = {u: i < 2 for i, u in enumerate(users)}
        strict = {u: ["A", "B"] + ["X"] * 8 for u in users}
        repair = {u: (list(strict[u]) if i < 5 else ["B", "A"] + ["X"] * 8)
                 for i, u in enumerate(users)}
        scores_strict = {u: 0.5 for u in users}
        scores_repair = {u: (0.5 if i % 2 == 0 else 0.1) for i, u in enumerate(users)}
        result = R.repair_validity_breakdown(
            users, fell_back, strict, repair, scores_strict, scores_repair)
        self.assertEqual(sum(result.values()), len(users))

    def test_a_missing_score_fails_loudly_rather_than_silently_dropping_a_user(self):
        with self.assertRaises(KeyError):
            R.repair_validity_breakdown(
                ["u1", "u2"], {"u1": False, "u2": False},
                {"u1": ["A"], "u2": ["A"]}, {"u1": ["A"], "u2": ["B"]},
                {"u1": 0.5}, {"u2": 0.5})  # u2 changed and needs scores_strict["u2"], which is absent


if __name__ == "__main__":
    unittest.main()

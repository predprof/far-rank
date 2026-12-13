"""Small deterministic checks for paired effects and their direction."""
import unittest

import numpy as np

from project.evaluation.paired_comparison import (
    BPR, INITIAL, POOLS, REPAIR, STRICT, check_primary, interval, paired_statistics,
)


class PairedComparisonTests(unittest.TestCase):
    def setUp(self):
        # Exhaustive ordered resamples for two users.
        self.draws = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

    def test_reference_must_use_pop_minus_history(self):
        contrast = dict(mean=0.25, ci_low=0.125, ci_high=0.375)
        reference = dict(contrast, pools=["pop", "own_freq_then_pop"], policy=REPAIR)
        check_primary(reference, contrast)
        with self.assertRaisesRegex(ValueError, "pop minus"):
            check_primary(dict(reference, pools=reference["pools"][::-1]), contrast)
        with self.assertRaises(AssertionError):
            check_primary(dict(reference, ci_low=-0.125), contrast)

    def test_percentiles(self):
        found = interval(np.array([0., 1.]), self.draws)
        self.assertAlmostEqual(found["mean"], 0.5)
        self.assertAlmostEqual(found["ci_low"], 0.0375)
        self.assertAlmostEqual(found["ci_high"], 0.9625)

    def test_matched_effects_cancel_even_if_marginal_means_differ(self):
        scores = {}
        for pool, offset in zip(POOLS, (0., 0.25)):
            start = np.array([0.25, 0.5]) + offset
            end = start + np.array([0.25, -0.25])
            scores[pool] = {INITIAL: start, BPR: start, STRICT: end, REPAIR: end}
        tables, effects, levels = paired_statistics(scores, self.draws)
        self.assertEqual(list(effects[REPAIR].values()), [0., 0., 0.])
        self.assertEqual(levels[REPAIR]["mean"], -0.25)
        self.assertEqual(tables[POOLS[0]]["contrasts"][f"{REPAIR} - {STRICT}"]["ci_high"], 0.)

    def test_pop_minus_history_uses_each_own_baseline(self):
        def pool(base, gain):
            start = np.array([base, base])
            return {INITIAL: start, BPR: start, STRICT: start, REPAIR: start + gain}

        scores = {"pop": pool(0., 0.25), "own_freq_then_pop": pool(0.75, -0.125)}
        _, interactions, levels = paired_statistics(scores, self.draws)
        self.assertEqual(interactions[REPAIR]["ci_low"], 0.375)
        self.assertEqual(interactions[REPAIR]["ci_high"], 0.375)
        self.assertLess(levels[REPAIR]["mean"], 0.0)


if __name__ == "__main__":
    unittest.main()

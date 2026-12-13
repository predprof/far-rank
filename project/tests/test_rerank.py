"""Policy, budget and bootstrap checks that need no package and no model."""

import unittest

import numpy as np

from project.algorithms import rerank
from project.evaluation import compare, llm_official

POOL = [f"GR{index:010d}" for index in range(50)]


def parse_ranking(raw, allowed):
    """Stand-in for the provided strict parser: ten in-pool ISINs or nothing."""
    if not isinstance(raw, str):
        raise ValueError("not a string")
    found = [token for token in raw.split() if token in allowed]
    if len(found) != 10 or len(set(found)) != 10:
        raise ValueError("not a clean ranking")
    return found, None


class PolicyTests(unittest.TestCase):
    def test_clean_generation_is_untouched_by_both_policies(self):
        wanted = POOL[20:30]
        produced, fell_back = rerank.apply(" ".join(wanted), POOL, parse_ranking)
        self.assertFalse(fell_back)
        self.assertEqual(produced["llm_strict"], wanted)
        self.assertEqual(produced["llm_repair"], wanted)

    def test_strict_falls_back_to_the_control_and_repair_does_not(self):
        partial = " ".join(POOL[40:45])
        produced, fell_back = rerank.apply(partial, POOL, parse_ranking)
        self.assertTrue(fell_back)
        self.assertEqual(produced["llm_strict"], POOL[:10])
        self.assertEqual(produced["llm_repair"][:5], POOL[40:45])
        self.assertNotEqual(produced["llm_repair"], POOL[:10])

    def test_repair_keeps_model_order_then_completes_from_the_pool(self):
        ranking = rerank.repair(f"{POOL[7]} {POOL[3]}", POOL)
        self.assertEqual(ranking[:2], [POOL[7], POOL[3]])
        self.assertEqual(len(set(ranking)), 10)
        self.assertTrue(set(ranking) <= set(POOL))

    def test_out_of_pool_and_repeated_identifiers_are_dropped(self):
        raw = f"{POOL[2]} GR9999999999 {POOL[2]} {POOL[5]}"
        self.assertEqual(rerank.salvage(raw, POOL), [POOL[2], POOL[5]])

    def test_a_failed_generation_still_yields_ten_in_pool_assets(self):
        produced, fell_back = rerank.apply(None, POOL, parse_ranking)
        self.assertTrue(fell_back)
        for ranking in produced.values():
            self.assertEqual(len(set(ranking)), 10)
            self.assertTrue(set(ranking) <= set(POOL))


class BudgetTests(unittest.TestCase):
    class Generator:
        """Refuses prompts over a fixed size, like the provided 8192 budget."""

        def __init__(self, limit):
            self.limit, self.attempts = limit, []

        def generate(self, prompt, max_new_tokens=512):
            self.attempts.append(len(prompt))
            if len(prompt) > self.limit:
                raise ValueError("prompt exceeds the context budget")
            return {"text": "ok", "input_tokens": len(prompt), "output_tokens": 1,
                    "seconds": 0.0}

    def test_history_is_halved_only_until_the_prompt_fits(self):
        generator = self.Generator(limit=10)
        result, cap = llm_official.generate_within_budget(
            generator, lambda size: "x" * size, 40, 512)
        self.assertEqual(cap, 10)
        self.assertEqual(generator.attempts, [40, 20, 10])
        self.assertEqual(result["text"], "ok")

    def test_a_prompt_that_already_fits_is_never_truncated(self):
        generator = self.Generator(limit=100)
        _, cap = llm_official.generate_within_budget(
            generator, lambda size: "x" * size, 40, 512)
        self.assertEqual(cap, 40)
        self.assertEqual(generator.attempts, [40])

    def test_an_impossible_prompt_raises_rather_than_silently_dropping_a_user(self):
        generator = self.Generator(limit=-1)
        with self.assertRaises(ValueError):
            llm_official.generate_within_budget(
                generator, lambda size: "x" * size, 4, 512)


class BootstrapTests(unittest.TestCase):
    def test_interval_brackets_the_mean_and_is_reproducible(self):
        values = list(np.random.default_rng(0).normal(0.02, 0.1, 400))
        first = compare.paired_bootstrap(values, 2000, 42)
        self.assertEqual(first, compare.paired_bootstrap(values, 2000, 42))
        self.assertLess(first["ci_low"], first["mean"])
        self.assertLess(first["mean"], first["ci_high"])
        self.assertEqual(first["users"], 400)

    def test_an_all_zero_difference_gives_a_zero_width_interval(self):
        result = compare.paired_bootstrap([0.0] * 50, 500, 42)
        self.assertEqual((result["mean"], result["ci_low"], result["ci_high"]),
                         (0.0, 0.0, 0.0))

    def test_a_clear_effect_excludes_zero(self):
        result = compare.paired_bootstrap([0.05] * 199 + [0.04], 2000, 42)
        self.assertGreater(result["ci_low"], 0.0)


if __name__ == "__main__":
    unittest.main()

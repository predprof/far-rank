"""Unit tests for hybrid recommendations. No data or model required."""
import unittest
from project.algorithms import prompt_recency
from project.algorithms.rank_fusion import fuse
from project.evaluation import hybrid


class RankFusionTests(unittest.TestCase):
    def setUp(self):
        self.pool = list("abcdefghijklmnopqrst")
        self.recency = self.pool[:10]
        self.qwen = self.pool[10:]

    def test_endpoints(self):
        self.assertEqual(fuse(self.pool, self.recency, self.qwen, 100), self.recency)
        self.assertEqual(fuse(self.pool, self.recency, self.qwen, 0), self.qwen)

    def test_recency_uses_only_visible_in_pool_items(self):
        payload = {
            "candidate_assets": [{"ISIN": i} for i in self.pool],
            "recent_buy_events_oldest_to_newest": [{"ISIN": i} for i in "kjzjk"],
            "buy_history_counts": [{"ISIN": i, "buy_count": n}
                                   for i, n in zip("zfeh", [99, 2, 4, 2])],
        }
        self.assertEqual(prompt_recency.rank(payload), list("kjefhabcdg"))

    def test_missing_items_and_ties(self):
        # Disjoint inputs. The earlier candidate wins any equal-score tie.
        self.assertEqual(fuse(self.pool, self.recency, self.qwen, 50), list("akblcmdneo"))
        self.assertEqual(fuse(self.pool, self.qwen, self.recency, 50), list("akblcmdneo"))
        self.assertEqual(fuse(self.pool, self.recency, self.qwen, 90), list("abcdefghik"))

    def test_overlap(self):
        reverse = self.recency[::-1]
        self.assertEqual(fuse(self.pool, reverse, self.recency, 50), self.recency)
        self.assertEqual(fuse(self.pool, reverse, self.recency, 70), reverse)
        shared = ["b"] + self.qwen[:9]
        self.assertEqual(fuse(self.pool, self.recency, shared, 50)[0], "b")

    def test_bad_rankings(self):
        for bad in [self.qwen[:-1], ["k"] * 10, ["?"] + self.qwen[1:]]:
            with self.assertRaises(ValueError):
                fuse(self.pool, self.recency, bad, 50)
        for bad in [-1, 101, 0.7]:
            with self.assertRaises(ValueError):
                fuse(self.pool, self.recency, self.qwen, bad)

    def test_grid_and_selection_guard(self):
        grid = hybrid.configurations()
        self.assertEqual(len(grid), 16)
        scores = {k: {"mean": i / 100} for i, k in enumerate(grid)}
        scores["oracle"] = {"mean": 1.0}
        choice = hybrid.select_hybrid(scores)
        self.assertEqual(choice["method"], list(grid)[-1])
        dev = dict(stage="development", users=300, nonempty=38, cutoff="2021-06-01",
                   end_exclusive="2021-07-01", selected_hybrid=choice, grid=grid, scores=scores)
        self.assertEqual(hybrid.frozen_choice(dev), choice)
        with self.assertRaises(ValueError):
            hybrid.frozen_choice(dict(dev, users=433))
        with self.assertRaises(ValueError):
            hybrid.frozen_choice(dict(dev, selected_hybrid=dict(choice, recency_pct=5)))
        scores[list(grid)[0]]["mean"] = scores[choice["method"]]["mean"]
        with self.assertRaises(ValueError):
            hybrid.select_hybrid(scores)

    def test_archive_column_names(self):
        self.assertEqual(hybrid.canonical_name("cbf/llm_provided"), "cbf/llm_strict")
        self.assertEqual(hybrid.canonical_name("pop/llm_repaired"), "pop/llm_repair")

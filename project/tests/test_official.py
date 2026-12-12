"""Regression checks for cache identity and complete, matched evaluation."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from project.algorithms import controls
from project.evaluation import official


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.settings = {"protocol": "official", "seed": 42, "source": "v1"}

    def cache(self):
        for name in official.CACHE_FILES:
            (self.root / name).write_text("original contents")
        official.write_json(self.root / "manifest.json", {
            "settings": self.settings,
            "artifacts_sha256": {name: official.sha256(self.root / name)
                                 for name in official.CACHE_FILES}})

    def test_empty_directory_is_a_new_run(self):
        (self.root / ".running").touch()
        self.assertIsNone(official.cached_run(self.root, self.settings))

    def test_identical_settings_reuse_cache(self):
        self.cache()
        self.assertIsNotNone(official.cached_run(self.root, self.settings))

    def test_changed_protocol_seed_or_source_refuses_cache(self):
        self.cache()
        for key in self.settings:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "settings mismatch"):
                official.cached_run(self.root, dict(self.settings, **{key: "changed"}))

    def test_missing_manifest_cannot_adopt_old_outputs(self):
        (self.root / "predictions.csv").write_text("old output")
        with self.assertRaisesRegex(ValueError, "Incomplete cache"):
            official.cached_run(self.root, self.settings)

    def test_tampered_pool_order_or_predictions_are_rejected(self):
        for name in official.CACHE_FILES:
            self.cache()
            (self.root / name).write_text("changed contents")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "artifact mismatch"):
                official.cached_run(self.root, self.settings)

    def test_missing_artifact_is_rejected(self):
        self.cache()
        (self.root / "predictions.csv").unlink()
        with self.assertRaisesRegex(ValueError, "artifact mismatch"):
            official.cached_run(self.root, self.settings)


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        package = os.environ.get("FAR_TRANS_PACKAGE")
        if not package:
            raise unittest.SkipTest("Set FAR_TRANS_PACKAGE to test against the official evaluator")
        cls.package = Path(package)
        cls.evaluator = controls.load_module(
            "test_official_evaluator", cls.package / "fkn_final_evaluate.py")

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.users = ["001", "002", "003"]
        self.assets = [f"GR{i:010d}" for i in range(60)]
        self.pools = {name: {uid: self.assets[:50] for uid in self.users}
                      for name in controls.POOL_NAMES}
        self.method = "pop/initial_order_first10"
        self.rankings = {self.method: {uid: self.assets[:10] for uid in self.users}}
        self.csv = self.root / "predictions.csv"

    def read(self):
        return official.read_predictions(self.evaluator, self.csv, self.users,
                                         self.assets, [self.method], self.pools)

    def test_complete_predictions_round_trip_with_string_ids(self):
        official.write_predictions(self.csv, self.rankings, self.users)
        self.assertEqual(self.read(), self.rankings)

    def test_incomplete_user_set_fails_instead_of_shrinking_mean(self):
        del self.rankings[self.method]["003"]
        official.write_predictions(self.csv, self.rankings, self.users[:2])
        with self.assertRaisesRegex(ValueError, "Missing 1"):
            self.read()

    def test_missing_method_fails(self):
        official.write_predictions(self.csv, {"other": self.rankings[self.method]}, self.users)
        with self.assertRaisesRegex(ValueError, "prediction method"):
            self.read()

    def test_duplicate_rank_fails(self):
        official.write_predictions(self.csv, self.rankings, self.users)
        text = self.csv.read_text()
        self.csv.write_text(text + text.splitlines()[1] + "\n")
        with self.assertRaisesRegex(ValueError, "Duplicate rank"):
            self.read()

    def test_duplicate_or_out_of_pool_asset_fails(self):
        for asset in (self.assets[1], self.assets[55]):
            self.rankings[self.method]["001"] = [asset] + self.assets[1:10]
            official.write_predictions(self.csv, self.rankings, self.users)
            with self.subTest(asset=asset), self.assertRaises(ValueError):
                self.read()

    def test_initial_control_must_preserve_candidate_order(self):
        self.rankings[self.method]["001"] = self.assets[:10][::-1]
        official.write_predictions(self.csv, self.rankings, self.users)
        with self.assertRaisesRegex(ValueError, "candidate order"):
            self.read()

    def test_pool_must_cover_all_users_with_unique_candidates(self):
        for kind in ("missing", "duplicate", "ineligible"):
            pools = copy.deepcopy(self.pools)
            if kind == "missing":
                del pools["pop"]["003"]
            else:
                pools["pop"]["001"][0] = self.assets[1] if kind == "duplicate" else "unknown"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                official.validate_pools(pools, self.users, self.assets, 50)

    def test_modified_official_protocol_is_rejected(self):
        protocol = json.loads((self.package / "protocol.json").read_text())
        protocol["cutoff"] = "2021-06-01"
        official.write_json(self.root / "protocol.json", protocol)
        with self.assertRaisesRegex(ValueError, "unchanged official"):
            official.load_protocol(self.root, self.root)

    def test_generation_loads_zero_day_horizon_and_all_official_users(self):
        protocol = json.loads((self.package / "protocol.json").read_text())
        starter = self.evaluator.starter
        users = [str(i) for i in range(433)]
        history = {uid: {"asset": 1} for uid in users}
        loaded = ({str(i): {} for i in range(785)}, {}, history, {}, "2021-09-01", {})
        with patch.object(starter, "load_data", return_value=loaded) as load:
            with patch.object(starter, "select_users", return_value=users) as select:
                official.load_data(starter, self.package, self.root, protocol)
        self.assertEqual(load.call_args.args[1:], ("2021-09-01", 0))
        self.assertEqual(select.call_args.args[3:], (None, self.package / "users.txt"))


class SavedRunTests(unittest.TestCase):
    """Optional integration checks against the real data and completed run."""

    @classmethod
    def setUpClass(cls):
        if not all(os.environ.get(key) for key in ("FAR_TRANS_PACKAGE", "FAR_TRANS_DATA")):
            raise unittest.SkipTest("Set FAR_TRANS_PACKAGE and FAR_TRANS_DATA to check the saved run")
        cls.package = Path(os.environ["FAR_TRANS_PACKAGE"])
        cls.data = Path(os.environ["FAR_TRANS_DATA"])
        cls.run_dir = Path(os.environ.get("FAR_TRANS_RUN", "project/results/local/controls-433"))

    def test_all_14_methods_match_standalone_official_evaluator(self):
        published = official.read_json(Path("project/results/final/controls-433/metrics.json"))
        for method in sorted(official.expected_methods()):
            with self.subTest(method=method):
                process = subprocess.run([
                    sys.executable, str(self.package / "fkn_final_evaluate.py"),
                    "--data-dir", str(self.data), "--predictions",
                    str(self.run_dir / "predictions.csv"), "--method", method,
                ], capture_output=True, text=True, check=True)
                scored = json.loads(process.stdout)
                self.assertEqual(scored["metrics"], published["metrics"][method])
                self.assertEqual(scored["protocol_sha256"], official.PROTOCOL_SHA256)
        reference = official.read_json(self.package / "reference_metrics/result.json")
        for method in controls.BASELINES:
            self.assertEqual(published["metrics"][method], reference["metrics"][method])

    def test_bpr_pairs_equal_the_deduplicated_official_history(self):
        from datetime import date

        evaluator = controls.load_module("history_check", self.package / "fkn_final_evaluate.py")
        protocol = official.load_protocol(self.package, self.data)
        assets, _, history, _, _, _ = official.load_data(
            evaluator.starter, self.package, self.data, protocol)
        pairs = controls.mf.read_pre_cutoff_buys(self.data, date.fromisoformat(protocol["cutoff"]))
        retained = {uid: items & set(assets) for uid, items in pairs.items()}
        retained = {uid: items for uid, items in retained.items() if items}
        self.assertEqual(retained, {uid: set(counts) for uid, counts in history.items()})

    def test_fresh_run_is_identical_and_second_run_reuses_cache(self):
        published = official.read_json(Path("project/results/final/controls-433/metrics.json"))
        environment = dict(os.environ, PYTHONHASHSEED="42", OPENBLAS_NUM_THREADS="1",
                           OMP_NUM_THREADS="1")
        with tempfile.TemporaryDirectory() as temporary:
            run_dir, summary = Path(temporary) / "run", Path(temporary) / "metrics.json"
            command = [sys.executable, "-m", "project.evaluation.official",
                       "--package-dir", str(self.package), "--data-dir", str(self.data),
                       "--run-dir", str(run_dir), "--summary", str(summary)]
            subprocess.run(command, env=environment, capture_output=True, check=True)
            fresh = official.read_json(summary)
            self.assertFalse(fresh["cache_reused"])
            self.assertEqual(fresh["metrics"], published["metrics"])
            self.assertEqual(fresh["artifacts_sha256"], published["artifacts_sha256"])
            subprocess.run(command, env=environment, capture_output=True, check=True)
            cached = official.read_json(summary)
            self.assertTrue(cached["cache_reused"])
            self.assertEqual(cached["metrics"], fresh["metrics"])
            self.assertEqual(cached["timings_seconds"], fresh["timings_seconds"])


if __name__ == "__main__":
    unittest.main()

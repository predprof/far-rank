"""Generate and score the existing controls under the frozen 433-user protocol."""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from project.algorithms import controls

PROTOCOL_SHA256 = "6bd2b7ef52c4e213f82537c73247e8d920ffcaa8430bff7153015ec23ea764a9"
SOURCE_FILES = (
    "project/algorithms/controls.py", "project/evaluation/official.py",
    "session3-retrieval/pools.py", "session3-retrieval/mf.py",
)
CACHE_FILES = ("pools.json", "predictions.csv")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_protocol(package, data_dir):
    if sha256(package / "protocol.json") != PROTOCOL_SHA256:
        raise ValueError("Use the unchanged official 433-user v2 package")
    protocol = read_json(package / "protocol.json")
    for name, expected in protocol["source_sha256"].items():
        if sha256(data_dir / name) != expected:
            raise ValueError(f"Dataset checksum mismatch: {name}")
    if sha256(package / protocol["users_file"]) != protocol["users_sha256"]:
        raise ValueError("Official users.txt checksum mismatch")
    return protocol


def load_data(starter, package, data_dir, protocol, evaluation=False):
    # Generation gets no evaluation labels. Only the scoring phase loads them.
    horizon = protocol["horizon_days"] if evaluation else 0
    assets, profiles, history, truth, end, excluded = starter.load_data(
        data_dir, protocol["cutoff"], horizon)
    users = starter.select_users(profiles, history, protocol["cohort"], None,
                                 package / protocol["users_file"])
    if (len(users) != protocol["users"] or len(set(users)) != len(users)
            or len(assets) != protocol["eligible_assets"]
            or not all(history.get(uid) for uid in users)):
        raise ValueError("Loaded cohort or eligible universe differs from the protocol")
    if evaluation and (end != protocol["end_exclusive"] or
                      sum(bool(truth.get(uid)) for uid in users) != protocol["nonempty_truth"]):
        raise ValueError("Evaluation window or truth coverage differs from the protocol")
    if not evaluation and truth:
        raise ValueError("Generation must not receive evaluation labels")
    return assets, profiles, history, truth, users, excluded


def expected_methods():
    return set(controls.BASELINES) | {
        f"{name}/{ranker}" for name in controls.POOL_NAMES
        for ranker in ("initial_order_first10", "bpr_mf")}


def validate_pools(pools, users, assets, size):
    if set(pools) != set(controls.POOL_NAMES):
        raise ValueError("Missing or unexpected candidate pool")
    for candidates in pools.values():
        if set(candidates) != set(users):
            raise ValueError("Candidate pool must cover every official user exactly once")
        for ranking in candidates.values():
            if (not isinstance(ranking, list) or len(ranking) != size
                    or len(set(ranking)) != size or not set(ranking) <= set(assets)):
                raise ValueError("Invalid candidate list")


def write_predictions(path, rankings, users):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "user_id", "rank", "ISIN"])
        for method, by_user in rankings.items():
            if set(by_user) != set(users):
                raise ValueError("Refusing to export an incomplete method")
            for uid in users:
                writer.writerows((method, uid, rank, isin)
                                 for rank, isin in enumerate(by_user[uid], 1))
    temporary.replace(path)


def read_predictions(evaluator, path, users, assets, methods, pools):
    with path.open(encoding="utf-8", newline="") as stream:
        present = {row["method"] for row in csv.DictReader(stream)}
    if present != set(methods):
        raise ValueError("Missing or unexpected prediction method")
    result = {}
    for method in sorted(methods):
        # Official parser rejects missing/extra users, ranks and duplicate ISINs.
        _, rows = evaluator.predictions(path, set(users), assets, 10, method)
        result[method] = {uid: [rows[uid][i] for i in range(1, 11)] for uid in users}
        if "/" in method:
            pool_name, ranker = method.split("/")
            for uid in users:
                ranking, candidates = result[method][uid], pools[pool_name][uid]
                if not set(ranking) <= set(candidates):
                    raise ValueError("Ranking contains an item outside its candidate pool")
                if ranker == "initial_order_first10" and ranking != candidates[:10]:
                    raise ValueError("Initial control differs from the saved candidate order")
    return result


def cached_run(run_dir, settings):
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        if any(path.name != ".running" for path in run_dir.iterdir()):
            raise ValueError("Incomplete cache: use a new empty run directory")
        return None
    manifest = read_json(manifest_path)
    if manifest["settings"] != settings:
        raise ValueError("Cache settings mismatch: use a new run directory")
    if set(manifest["artifacts_sha256"]) != set(CACHE_FILES):
        raise ValueError("Incomplete cache manifest")
    for name, expected in manifest["artifacts_sha256"].items():
        if not (run_dir / name).is_file() or sha256(run_dir / name) != expected:
            raise ValueError(f"Cache artifact mismatch: {name}")
    return manifest


def run(args):
    started = time.perf_counter()
    if os.environ.get("PYTHONHASHSEED") != "42":
        raise ValueError("Start Python with PYTHONHASHSEED=42 for stable content-score ties")
    protocol = load_protocol(args.package_dir, args.data_dir)
    evaluator = controls.load_module("official_evaluator", args.package_dir / "fkn_final_evaluate.py")
    starter = evaluator.starter
    if not 10 <= args.candidate_count <= protocol["eligible_assets"]:
        raise ValueError("Candidate count must be between 10 and the eligible-universe size")
    if args.factors < 1 or args.epochs < 1:
        raise ValueError("BPR factors and epochs must be positive")
    settings = {
        "protocol_sha256": PROTOCOL_SHA256, "protocol": protocol,
        "pools": list(controls.POOL_NAMES), "candidate_count": args.candidate_count,
        "bpr": {"factors": args.factors, "epochs": args.epochs, "seed": args.seed,
                "lr": 0.05, "reg": 0.01},
        "source_sha256": {name: sha256(controls.ROOT / name) for name in SOURCE_FILES},
        "package_source_sha256": {name: sha256(args.package_dir / name) for name in (
            "fkn_final_evaluate.py", "far_trans_starter/starter.py")},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "system": platform.system(), "machine": platform.machine(),
                        "pythonhashseed": os.environ["PYTHONHASHSEED"],
                        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
                        "omp_num_threads": os.environ.get("OMP_NUM_THREADS")},
    }
    args.run_dir.mkdir(parents=True, exist_ok=True)
    # Refuse concurrent writers; an interrupted run requires a fresh directory.
    lock = args.run_dir / ".running"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        raise ValueError("Run directory is already locked; use a new directory") from None
    try:
        manifest = cached_run(args.run_dir, settings)
        assets, profiles, history, _, users, excluded = load_data(
            starter, args.package_dir, args.data_dir, protocol)
        if manifest is None:
            pools, rankings = controls.build(starter, args.data_dir, protocol["cutoff"],
                                             users, assets, profiles, history, args.candidate_count)
            prepared = time.perf_counter()
            model = controls.mf.fit(args.data_dir, protocol["cutoff"], set(assets), **settings["bpr"])
            trained = time.perf_counter()
            cold = controls.rank(model, users, pools, rankings)
            ranked = time.perf_counter()
            validate_pools(pools, users, assets, args.candidate_count)
            write_json(args.run_dir / "pools.json", pools)
            write_predictions(args.run_dir / "predictions.csv", rankings, users)
            read_predictions(evaluator, args.run_dir / "predictions.csv", users, assets,
                             expected_methods(), pools)
            generated = time.perf_counter()
            manifest = {
                "settings": settings,
                "code_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=controls.ROOT, text=True).strip(),
                "artifacts_sha256": {name: sha256(args.run_dir / name) for name in CACHE_FILES},
                "bpr": {key: model[key] for key in ("n_users", "n_items", "n_pairs", "losses")},
                "bpr_cold_users": cold, "excluded_rows": excluded,
                "timings_seconds": {"checks_load_and_pool_build": prepared - started,
                                    "bpr_training": trained - prepared,
                                    "ranking_all_pools": ranked - trained,
                                    "export_and_validation": generated - ranked,
                                    "total_generation_including_training": generated - started,
                                    "generation_excluding_training": generated - started - (trained - prepared)},
            }
            write_json(args.run_dir / "manifest.json", manifest)
            reused = False
        else:
            pools = read_json(args.run_dir / "pools.json")
            reused = True
        validate_pools(pools, users, assets, args.candidate_count)
        rankings = read_predictions(evaluator, args.run_dir / "predictions.csv", users,
                                    assets, expected_methods(), pools)
        # Predictions are complete and frozen before any future purchases are loaded.
        _, _, _, truth, eval_users, _ = load_data(
            starter, args.package_dir, args.data_dir, protocol, evaluation=True)
        if users != eval_users:
            raise ValueError("Generation and evaluation cohorts differ")
        metrics = {method: starter.aggregate([
            {"relevant_count": len(truth.get(uid, set())),
             "ndcg_at_10": starter.ndcg10(by_user[uid], truth.get(uid, set()))}
            for uid in users]) for method, by_user in rankings.items()}
        result = dict(manifest, cache_reused=reused, metrics=metrics,
                      official_evaluation=True, llm_inference=False)
        if args.export_method:
            if args.export_method not in rankings:
                raise ValueError("Unknown export method")
            destination = args.run_dir / "submission" / "predictions.csv"
            destination.parent.mkdir(exist_ok=True)
            write_predictions(destination, {args.export_method: rankings[args.export_method]}, users)
            evaluator.predictions(destination, set(users), assets, 10, None)
        write_json(args.summary, result)
        print(f"Official controls: {len(users)} users, {len(assets)} assets; cache reused: {reused}")
        for method, values in metrics.items():
            print(f"{method:40s} {values['ndcg_at_10']:.12f}  ({values['users']} users)")
        return result
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--candidate-count", type=int, default=50)
    parser.add_argument("--factors", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-method", choices=sorted(expected_methods()))
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")
    except OSError:
        parser.exit(1, "Error: cannot access an input/output file; check the supplied directory options\n")


if __name__ == "__main__":
    main()

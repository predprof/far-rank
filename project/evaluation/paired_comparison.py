"""Audit and compare two frozen FAR-Rank pools with a paired user bootstrap.

Run python -m project.evaluation.paired_comparison from the repository root.
See project/reports/paired-433.md for input requirements.
All row-level files, CLI logs and raw comparison outputs stay in results/local.
"""
import argparse
import itertools
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from project.algorithms import controls, rerank
from project.evaluation import compare, llm_official, official


PROJECT = Path(__file__).resolve().parents[1]
LOCAL = PROJECT / "results" / "local"
AUDIT = LOCAL / "paired-433"
POOLS = ("pop", "own_freq_then_pop")
INITIAL, BPR, STRICT, REPAIR = METHODS = (
    "initial_order_first10", "bpr_mf", "llm_strict", "llm_repair"
)
N, DRAWS, SEED = 433, 10_000, 42


def check(ok, message):
    if not ok:
        raise ValueError(message)


def check_sources(package, control_dir, manifest):
    for base, field in [(controls.ROOT, "source_sha256"), (package, "package_source_sha256")]:
        for name, sha in manifest["settings"][field].items():
            check(official.sha256(base / name) == sha, f"Source mismatch for {name}")
    for name in ("pools.json", "predictions.csv"):
        check(official.sha256(control_dir / name) == manifest["artifacts_sha256"][name],
              f"Changed control artifact {name}")


def policies(directory, pool, users, candidates, parser, manifest):
    """Check all prompt inputs and bind each response to the matching control."""
    paths = ["identity.json", "generation_meta.json", "responses.jsonl", "generations.jsonl"]
    identity = official.read_json(directory / paths[0])
    meta = official.read_json(directory / paths[1])
    responses, logs = (compare.read_jsonl(directory / name) for name in paths[2:])
    check(identity == meta["identity"] and identity["pool"] == pool, "Pool metadata")
    check(identity["pools_sha256"] == manifest["artifacts_sha256"]["pools.json"]
          and identity["protocol_sha256"] == manifest["settings"]["protocol_sha256"],
          "Generation does not match the control run")
    check(len(logs) == len(responses) == meta["users"] == N
          and [r["user_id"] for r in responses] == list(users), "Official user coverage")
    runtime = {k: v for k, v in meta["runtime"].items() if k not in ("new_calls", "cache_hits")}
    check(identity["candidate_count"] == 50 and runtime["model"] == identity["model"]
          and runtime["resolved_revision"] == identity["revision"]
          and runtime["device"] == identity["device"] and identity["decoding"] == "greedy"
          and runtime["do_sample"] is False and runtime["thinking"] is False, "Runtime settings")
    rankings = {name: {} for name in (STRICT, REPAIR)}
    fallback_count = changed = 0
    for uid, response, log in zip(users, responses, logs, strict=True):
        check(response["pool"] == pool and log["settings"] == runtime
              and log["max_new_tokens"] == identity["max_new_tokens"], "Non-uniform runtime")
        check(llm_official.prompt_sha256(log["prompt"]) == response["prompt_sha256"]
              and log["response"]["text"] == response["raw_response"], "Journal mismatch")
        context = json.loads(log["prompt"].split("\n", 1)[1])
        check([c["ISIN"] for c in context["candidate_assets"]] == candidates[uid],
              "Prompt and controls differ in candidate membership or order")
        produced, fallback = rerank.apply(response["raw_response"], candidates[uid], parser)
        fallback_count += int(fallback)
        changed += int(produced[REPAIR] != produced[STRICT])
        if fallback:
            check(produced[STRICT] == candidates[uid][:10], "Unexpected strict fallback")
        for method, ranking in produced.items():
            check(len(ranking) == len(set(ranking)) == 10
                  and set(ranking) <= set(candidates[uid]), "Invalid top ten")
            rankings[method][uid] = ranking

    settings = ({k: v for k, v in identity.items() if k != "pool"}, runtime, meta["environment"])
    audit = dict(strict_fallbacks=fallback_count, changed_by_repair=changed,
                 history_truncated=sum(r["history_truncated"] for r in responses),
                 cache_hits=sum(r["cache_hit"] for r in logs),
                 sha256={name: official.sha256(directory / name) for name in paths})
    return rankings, settings, audit


def interval(values, draws):
    means = values[draws].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(mean=float(values.mean()), ci_low=float(lo), ci_high=float(hi))


def paired_statistics(scores, draws):
    """Use exactly the same users in each bootstrap replicate for all contrasts."""
    result = {}
    for pool in POOLS:
        scores_p = scores[pool]
        result[pool] = {
            "scores": {m: interval(scores_p[m], draws) for m in METHODS},
            "contrasts": {
                f"{b} - {a}": interval(scores_p[b] - scores_p[a], draws)
                for a, b in itertools.combinations(METHODS, 2)
            },
        }
    pop, own = (scores[p] for p in POOLS)
    interactions = {}
    for m in [REPAIR, STRICT, BPR]:
        differences = (pop[m] - pop[INITIAL]) - (own[m] - own[INITIAL])
        interactions[m] = interval(differences, draws)
    between = {m: interval(pop[m] - own[m], draws) for m in METHODS}
    return result, interactions, between


def crosscheck(reference, tables, interactions, audits):
    """Require the reference comparison to use the planned pop-minus-history order."""
    for pool in POOLS:
        check(audits[pool]["strict_fallbacks"] == reference["strict_fallbacks"][pool],
              "Different fallback count")
        for m in METHODS:
            key = f"{pool}/{m}"
            np.testing.assert_allclose(tables[pool]["scores"][m]["mean"], reference["means"][key],
                                       rtol=0, atol=1e-12)
            if m != INITIAL:
                gain = tables[pool]["contrasts"][f"{m} - {INITIAL}"]
                for k, value in gain.items():
                    np.testing.assert_allclose(value, reference["gains"][key][k], atol=1e-12, rtol=0)
    check_primary(reference["difference_of_gains"], interactions[REPAIR])


def check_primary(other, main):
    check(other is not None and other["pools"] == list(POOLS) and other["policy"] == REPAIR,
          "Expected repair gains for pop minus own_freq_then_pop")
    np.testing.assert_allclose([main["mean"], main["ci_low"], main["ci_high"]],
                               [other["mean"], other["ci_low"], other["ci_high"]],
                               rtol=0, atol=1e-12)


def evaluate_csv(package, data, path, method, users, truth, evaluator, assets):
    """Invoke the instructor CLI on a single-method CSV. Recheck scores independently."""
    raw = subprocess.check_output([sys.executable, "-B", str(package / "fkn_final_evaluate.py"),
                                   "--data-dir", str(data), "--predictions", str(path)], text=True)
    summary = json.loads(raw)
    path.with_suffix(".json").write_text(raw, encoding="utf-8")
    check(summary["method"] == method and summary["predictions_sha256"] == official.sha256(path)
          and summary["protocol_sha256"] == official.sha256(package / "protocol.json")
          and summary["metrics"]["users"] == N, "Unexpected evaluator response")
    _, by_user = evaluator.predictions(path, set(users), assets, 10, None)
    weights = [1 / math.log2(rank + 1) for rank in range(1, 11)]
    values = []
    for uid in users:
        relevant = truth.get(uid, set())
        dcg = sum(w for r, w in enumerate(weights, 1) if by_user[uid][r] in relevant)
        idcg = sum(weights[:len(relevant)])
        values.append(dcg / idcg if idcg else 0.0)
    values = np.asarray(values)
    np.testing.assert_allclose(values.mean(), summary["metrics"]["ndcg_at_10"], rtol=0, atol=1e-12)
    return values, summary["metrics"]["ndcg_at_10"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--package-dir", type=Path, required=True)
    cli.add_argument("--data-dir", type=Path, required=True)
    cli.add_argument("--run-dir", type=Path, required=True)
    cli.add_argument("--pop", type=Path, default=LOCAL / "pop-433")
    cli.add_argument("--own", type=Path, default=LOCAL / "own-freq-then-pop-433")
    cli.add_argument("--output", type=Path,
                     default=PROJECT / "results/final/paired-433/metrics.json")
    args = cli.parse_args()
    os.umask(0o077)
    package, data, ctrl = args.package_dir.resolve(), args.data_dir.resolve(), args.run_dir.resolve()
    manifest = official.read_json(ctrl / "manifest.json")
    check_sources(package, ctrl, manifest)
    protocol = official.load_protocol(package, data)
    check(protocol == manifest["settings"]["protocol"], "Protocol mismatch")
    evaluator = controls.load_module("paired_evaluator", package / "fkn_final_evaluate.py")
    starter = evaluator.starter
    llm_dir = package / llm_official.LLM_SUBDIR
    parser = controls.load_module("paired_parser", llm_dir / "ranker.py").parse_ranking
    assets, _, _, _, users, _ = official.load_data(starter, package, data, protocol)
    pools = official.read_json(ctrl / "pools.json")
    official.validate_pools(pools, users, assets, 50)
    controls_by_user = official.read_predictions(evaluator, ctrl / "predictions.csv", users,
                                                 assets, official.expected_methods(), pools)

    # Freeze and validate all top tens before reading future purchases.
    files, audits, setups = {}, {}, []
    folder = AUDIT / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    for pool, directory in zip(POOLS, [args.pop, args.own], strict=True):
        rankings, settings, audits[pool] = policies(
            directory, pool, users, pools[pool], parser, manifest)
        setups.append(settings)
        for method in METHODS:
            key = f"{pool}/{method}"
            path = folder / f"{pool}__{method}.csv"
            order = controls_by_user[key] if method in (BPR, INITIAL) else rankings[method]
            official.write_predictions(path, {key: order}, users)
            evaluator.predictions(path, set(users), assets, 10, None)
            files[key] = path
    check(setups[0] == setups[1], "Different generation settings across pools")
    print("Validated both pools and eight frozen prediction files.", flush=True)

    _, _, _, truth, scored_users, _ = official.load_data(
        starter, package, data, protocol, evaluation=True)
    check(users == scored_users, "User alignment changed")
    scores = {pool: {} for pool in POOLS}
    for key, path in files.items():
        pool, method = key.split("/")
        scores[pool][method], mean = evaluate_csv(
            package, data, path, key, users, truth, evaluator, assets)
        print(f"Official {key} {mean:.9f}", flush=True)

    draws = np.random.default_rng(SEED).integers(0, N, size=(DRAWS, N))
    tables, interactions, between = paired_statistics(scores, draws)
    reference = compare.run(SimpleNamespace(
        package_dir=package, data_dir=data, llm_dir=llm_dir, run_dir=ctrl, candidate_count=50,
        generations=[args.pop, args.own], bootstrap_iterations=DRAWS, seed=SEED,
        summary=AUDIT / "comparison.json"))
    crosscheck(reference, tables, interactions, audits)
    primary = interactions[REPAIR]
    decision = ("supported" if primary["ci_low"] > 0 else
                "opposite direction" if primary["ci_high"] < 0 else "inconclusive")
    common, runtime, env = setups[0]
    output = dict(
        metric="macro nDCG@10", users=N, pool_order=list(POOLS),
        primary="(pop repair - pop initial) - (own repair - own initial)",
        criterion="The 95% paired percentile interval must be strictly positive.",
        decision=decision, bootstrap=dict(draws=DRAWS, seed=SEED, unit="user",
            confidence=0.95, method="percentile", secondary_intervals="pointwise, unadjusted"),
        pools=tables, gain_differences_pop_minus_own=interactions, scores_pop_minus_own=between,
        protocol=protocol, generation_settings=common, generation_runtime=runtime,
        generation_environment=env, generation_audit=audits,
        controls_commit=manifest["code_commit"],
        comparison_source_sha256={
            name: official.sha256(controls.ROOT / name) for name in (
                "project/evaluation/compare.py", "project/evaluation/llm_official.py",
                "project/algorithms/rerank.py", "session2-ranker/repair.py")
        },
        evaluation=dict(python=platform.python_version(), numpy=np.__version__,
                        analysis_sha256=official.sha256(Path(__file__)),
                        evaluator_sha256=official.sha256(package / "fkn_final_evaluate.py"),
                        control_predictions_sha256=official.sha256(ctrl / "predictions.csv"),
                        checks="Eight instructor CLI scores and the reference gains matched within 1e-12.",
                        predictions_sha256={k: official.sha256(v) for k, v in files.items()}))
    official.write_json(args.output, output)
    print("Verified", decision, primary, flush=True)


if __name__ == "__main__":
    main()

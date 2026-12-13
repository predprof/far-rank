"""Score the LLM policies against their matched controls, with paired CIs.

Truth is loaded here and only here, after the generations are frozen. Every
method in a comparison is scored on the same official users, the same
candidates in the same order, and the same labels, so a difference between
two columns is the policy and nothing else.

The reported effect is the gain over each pool's own initial order, and the
headline test is whether those gains differ between pools. Both use a paired
bootstrap over users, because the same users are scored under every method.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from project.algorithms import controls, rerank
from project.evaluation import llm_official, official


def paired_bootstrap(values, iterations, seed):
    """Mean and a 95% percentile interval, resampling users with replacement."""
    sample = np.asarray(values, dtype=float)
    generator = np.random.default_rng(seed)
    draws = sample[generator.integers(0, sample.size, size=(iterations, sample.size))]
    means = draws.mean(axis=1)
    return {"mean": float(sample.mean()),
            "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)),
            "users": int(sample.size)}


def read_jsonl(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_generations(directory, pools_sha):
    """One pool's frozen generations, bound to the candidates they ranked."""
    identity = official.read_json(directory / "identity.json")
    if identity["pools_sha256"] != pools_sha:
        raise ValueError(f"{directory}: generations rank a different candidate file")
    rows = {row["user_id"]: row for row in read_jsonl(directory / "responses.jsonl")}
    return identity, rows, official.read_json(directory / "generation_meta.json")


def run(args):
    protocol = official.load_protocol(args.package_dir, args.data_dir)
    evaluator = controls.load_module("official_evaluator",
                                     args.package_dir / "fkn_final_evaluate.py")
    starter = evaluator.starter
    parse_ranking = controls.load_module(
        "provided_ranker", args.llm_dir / "ranker.py").parse_ranking

    assets, _, _, truth, users, _ = official.load_data(
        starter, args.package_dir, args.data_dir, protocol, evaluation=True)
    pools = official.read_json(args.run_dir / "pools.json")
    official.validate_pools(pools, users, assets, args.candidate_count)
    pools_sha = official.sha256(args.run_dir / "pools.json")
    controlled = official.read_predictions(
        evaluator, args.run_dir / "predictions.csv", users, assets,
        official.expected_methods(), pools)

    scores, meta, fallbacks = {}, {}, {}
    for method, by_user in controlled.items():
        scores[method] = {uid: starter.ndcg10(by_user[uid], truth.get(uid, set()))
                          for uid in users}
    for directory in args.generations:
        identity, rows, generation_meta = load_generations(directory, pools_sha)
        pool = identity["pool"]
        if set(rows) != set(users):
            raise ValueError(f"{directory}: generations miss official users")
        meta[pool], fallbacks[pool] = generation_meta, 0
        rankings = {name: {} for name in rerank.POLICIES}
        for uid in users:
            produced, fell_back = rerank.apply(
                rows[uid].get("raw_response"), pools[pool][uid], parse_ranking)
            fallbacks[pool] += int(fell_back)
            for name, ranking in produced.items():
                if not set(ranking) <= set(pools[pool][uid]) or len(set(ranking)) != 10:
                    raise ValueError(f"{uid}: {name} left the candidate pool")
                rankings[name][uid] = ranking
        for name, by_user in rankings.items():
            scores[f"{pool}/{name}"] = {
                uid: starter.ndcg10(by_user[uid], truth.get(uid, set()))
                for uid in users}

    means = {method: float(np.mean([by_user[uid] for uid in users]))
             for method, by_user in scores.items()}
    # Pools keep the order they were passed on the command line, so the sign of
    # the difference of gains is the team's and not alphabetical chance.
    gains, pools_tested = {}, list(meta)
    for pool in pools_tested:
        control = scores[f"{pool}/initial_order_first10"]
        for name in rerank.POLICIES + ("bpr_mf",):
            key = f"{pool}/{name}"
            gains[key] = paired_bootstrap(
                [scores[key][uid] - control[uid] for uid in users],
                args.bootstrap_iterations, args.seed)

    difference = None
    if len(pools_tested) == 2:
        first, second = pools_tested
        difference = {
            "pools": [first, second], "policy": "llm_repair",
            **paired_bootstrap(
                [(scores[f"{first}/llm_repair"][uid] - scores[f"{first}/initial_order_first10"][uid])
                 - (scores[f"{second}/llm_repair"][uid] - scores[f"{second}/initial_order_first10"][uid])
                 for uid in users], args.bootstrap_iterations, args.seed)}

    summary = {
        "protocol": protocol, "users": len(users), "means": means, "gains": gains,
        "difference_of_gains": difference, "strict_fallbacks": fallbacks,
        "bootstrap": {"iterations": args.bootstrap_iterations, "seed": args.seed,
                      "paired_over": "users"},
        "generation": {pool: {key: value for key, value in record.items()
                              if key != "identity"} for pool, record in meta.items()},
        "generation_identity": {pool: record["identity"] for pool, record in meta.items()},
    }
    official.write_json(args.summary, summary)
    write_tables(args.summary.with_suffix(".md"), summary, pools_tested)
    for method in sorted(means):
        print(f"{method:40s} {means[method]:.6f}")
    return summary


def write_tables(path, summary, pools_tested):
    lines = ["# LLM reranking under the official protocol", "",
             f"Mean nDCG@10 over all {summary['users']} official users.", "",
             "| Pool | initial order | BPR-MF | LLM strict | LLM repair |",
             "|---|---:|---:|---:|---:|"]
    for pool in pools_tested:
        cells = [summary["means"][f"{pool}/{name}"] for name in
                 ("initial_order_first10", "bpr_mf", "llm_strict", "llm_repair")]
        lines.append(f"| `{pool}` | " + " | ".join(f"{value:.4f}" for value in cells) + " |")
    lines += ["", "Gain over each pool's own initial order, 95% paired bootstrap CI.", "",
              "| Pool | Method | Gain | 95% CI |", "|---|---|---:|---|"]
    for pool in pools_tested:
        for name in ("llm_strict", "llm_repair", "bpr_mf"):
            gain = summary["gains"][f"{pool}/{name}"]
            lines.append(f"| `{pool}` | {name} | {gain['mean']:+.4f} | "
                         f"[{gain['ci_low']:+.4f}, {gain['ci_high']:+.4f}] |")
    if summary["difference_of_gains"]:
        difference = summary["difference_of_gains"]
        lines += ["", f"Difference of repair gains, `{difference['pools'][0]}` minus "
                      f"`{difference['pools'][1]}`: **{difference['mean']:+.4f}** "
                      f"(95% CI [{difference['ci_low']:+.4f}, {difference['ci_high']:+.4f}])."]
    lines += ["", "Strict-policy fallbacks (rows that are the control, not a model output):", ""]
    for pool, count in sorted(summary["strict_fallbacks"].items()):
        lines.append(f"- `{pool}`: {count} of {summary['users']} users")
    lines += ["", "Generation cost:", ""]
    for pool, record in sorted(summary["generation"].items()):
        lines.append(f"- `{pool}`: {record['generation_seconds'] / 60:.1f} min, "
                     f"{record['input_tokens']:,} input and {record['output_tokens']:,} "
                     f"output tokens, {record['truncated_users']} users with a truncated history")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--generations", type=Path, nargs="+", required=True,
                        help="one directory per pool; the difference of gains is "
                             "reported as the first pool minus the second")
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--llm-dir", type=Path,
                        help="defaults to the official package's LLM baselines")
    parser.add_argument("--candidate-count", type=int, default=50)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.llm_dir is None:
        args.llm_dir = args.package_dir / llm_official.LLM_SUBDIR
    try:
        run(args)
    except (ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

"""Compute the paper's supplementary tables from committed, validated inputs.

Covers three analyses in the short paper that paired_comparison.py does not:
Table IV's extra comparators and Holm-adjusted significance tests against the
selected hybrid, Table V's reachability/oracle/repeat-purchase decomposition,
and Table VI's sparse-history comparison. Every number was already verified
by hand against this exact logic before this script was written; it exists
so the same numbers are reproducible from the repository alone.

Run python -m project.evaluation.supplementary from the repository root.
Requires the same --pop/--own generation directories as paired_comparison.py
and the frozen hybrid selection in results/development/hybrid-d300.
"""
import argparse
import csv
import datetime
import json
import os
from pathlib import Path

import numpy as np

from project.algorithms import controls, prompt_recency, rank_fusion, rerank
from project.evaluation import compare, hybrid as H, llm_official, official
from project.evaluation import paired_comparison as pc
from project.evaluation.paired_comparison import check

OUTPUT = pc.PROJECT / "results/final/supplementary-433"
SIGN_DRAWS, SIGN_SEED = 100_000, 42


def holm(pvalues):
    """Holm step-down adjustment; returns one adjusted p per input key."""
    order = sorted(pvalues, key=pvalues.get)
    m = len(order)
    adjusted, running = {}, 0.0
    for i, key in enumerate(order):
        running = max(running, pvalues[key] * (m - i))
        adjusted[key] = min(running, 1.0)
    return adjusted


def sign_flip_p(diff, rng):
    """Two-sided paired sign-flip permutation p-value against zero mean."""
    observed = abs(diff.mean())
    signs = rng.choice((-1, 1), size=(SIGN_DRAWS, diff.size))
    permuted = (signs * diff).mean(axis=1)
    exceed = int(np.sum(np.abs(permuted) >= observed))
    return (exceed + 1) / (SIGN_DRAWS + 1)


def bootstrap_ci(diff, rng):
    n = diff.size
    draws = rng.integers(0, n, size=(pc.DRAWS, n))
    means = diff[draws].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(mean=float(diff.mean()), ci_low=float(lo), ci_high=float(hi))


def read_pre_cutoff_buy_events(data_dir, cutoff, eligible):
    """Count every pre-cutoff Buy transaction per customer (events, not distinct assets).

    Matches the convention in session3-retrieval/results/ALINA_D300.md ("165
    users with one to three historical Buy events"), not distinct-ISIN counts.
    """
    counts = {}
    with (Path(data_dir) / "transactions.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["transactionType"] != "Buy":
                continue
            if row["transactionID"].strip().startswith("-"):
                continue  # reconstructed initial position, excluded like the official loader
            if datetime.date.fromisoformat(row["timestamp"][:10]) >= cutoff:
                continue
            if row["ISIN"] not in eligible:
                continue
            counts[row["customerID"]] = counts.get(row["customerID"], 0) + 1
    return counts


def ndcg_weights(n):
    return [1 / np.log2(r + 1) for r in range(1, n + 1)]


def oracle_ndcg(targets, candidates):
    """Best achievable nDCG@10 from reordering this candidate set alone."""
    if not targets:
        return 0.0
    reachable = len(targets & candidates)
    k = min(10, reachable)
    w = ndcg_weights(10)
    ideal = ndcg_weights(min(10, len(targets)))
    return sum(w[:k]) / sum(ideal)


def split_gain(ranking, prior_assets, targets, weights, ideal_denominator):
    """nDCG@10 numerator split into repeat-purchase and first-time-purchase hits."""
    repeat = new = 0.0
    for rank, isin in enumerate(ranking[:10]):
        if isin not in targets:
            continue
        (repeat_, new_) = (weights[rank], 0.0) if isin in prior_assets else (0.0, weights[rank])
        repeat += repeat_
        new += new_
    denom = ideal_denominator if ideal_denominator else 1.0
    return repeat / denom, new / denom


def table_v(users, pools, truth):
    """Reachability and oracle ceiling per pool, from the official truth sets."""
    rows = {}
    for pool_name in pc.POOLS:
        pool = pools[pool_name]
        total = reachable = no_reachable = 0
        oracle_scores = []
        for uid in users:
            targets = truth.get(uid, set())
            candidates = set(pool[uid])
            reach = targets & candidates
            total += len(targets)
            reachable += len(reach)
            if targets and not reach:
                no_reachable += 1
            oracle_scores.append(oracle_ndcg(targets, candidates))
        rows[pool_name] = dict(
            total_pairs=total, reachable_pairs=reachable,
            reachable_share=reachable / total if total else 0.0,
            users_no_reachable=no_reachable, oracle_mean=float(np.mean(oracle_scores)))
    return rows


def repeat_vs_new(users, pools, policies_by_pool, controls_by_user, history, truth):
    weights = ndcg_weights(10)
    rows = {}
    for pool_name in pc.POOLS:
        repair_orders = policies_by_pool[pool_name][pc.REPAIR]
        initial_orders = controls_by_user[f"{pool_name}/{pc.INITIAL}"]
        wins = ties = losses = 0
        gain_repeat_vals, gain_new_vals = [], []
        for uid in users:
            targets = truth.get(uid, set())
            prior = set(history.get(uid, {}))
            ideal = sum(ndcg_weights(min(10, len(targets)))) if targets else 0.0
            r_repeat, r_new = split_gain(repair_orders[uid], prior, targets, weights, ideal)
            i_repeat, i_new = split_gain(initial_orders[uid], prior, targets, weights, ideal)
            gain_repeat_vals.append(r_repeat - i_repeat)
            gain_new_vals.append(r_new - i_new)
            full_repair = r_repeat + r_new
            full_initial = i_repeat + i_new
            if full_repair > full_initial + 1e-12:
                wins += 1
            elif full_repair < full_initial - 1e-12:
                losses += 1
            else:
                ties += 1
        rows[pool_name] = dict(
            wins=wins, ties=ties, losses=losses,
            gain_from_repeat_purchases=float(np.mean(gain_repeat_vals)),
            gain_from_new_purchases=float(np.mean(gain_new_vals)))
    return rows


def table_vi(users, event_counts, controls_by_user, policies_by_pool, truth, rng):
    sparse = [uid for uid in users if 1 <= event_counts.get(uid, 0) <= 3]
    rows = {}
    for pool_name in pc.POOLS:
        scores = {}
        for method_label, orders in (
            ("initial", controls_by_user[f"{pool_name}/{pc.INITIAL}"]),
            ("bpr_mf", controls_by_user[f"{pool_name}/{pc.BPR}"]),
            ("repair", policies_by_pool[pool_name][pc.REPAIR]),
        ):
            scores[method_label] = np.array(
                [official_ndcg10(orders[uid], truth.get(uid, set())) for uid in sparse])
        diff = scores["repair"] - scores["bpr_mf"]
        rows[pool_name] = dict(
            n_users=len(sparse),
            initial_mean=float(scores["initial"].mean()),
            bpr_mf_mean=float(scores["bpr_mf"].mean()),
            repair_mean=float(scores["repair"].mean()),
            **bootstrap_ci(diff, rng))
    return dict(n_users=len(sparse), pools=rows)


def official_ndcg10(ranking, targets):
    if not targets:
        return 0.0
    weights = ndcg_weights(10)
    gain = sum(weights[r] for r, isin in enumerate(ranking[:10]) if isin in targets)
    ideal = sum(ndcg_weights(min(10, len(targets))))
    return gain / ideal


def table_iv(users, hybrid_scores, comparators, rng_bootstrap, rng_sign):
    rows, pvalues = {}, {}
    for name, scores in comparators.items():
        diff = hybrid_scores - scores
        ci = bootstrap_ci(diff, rng_bootstrap)
        p = sign_flip_p(diff, rng_sign)
        rows[name] = dict(comparator_mean=float(scores.mean()), gain=ci["mean"],
                          ci_low=ci["ci_low"], ci_high=ci["ci_high"], p_raw=p)
        pvalues[name] = p
    adjusted = holm(pvalues)
    for name in rows:
        rows[name]["p_holm"] = adjusted[name]
    return rows


def write_markdown(path, output):
    lines = ["# Supplementary tables (paper Tables IV-VI)", "",
             f"Mean nDCG@10 over all {output['users']} official users. "
             f"Hybrid: `{output['hybrid_method']}`, mean {output['hybrid_mean']:.6f}.", "",
             "## Table IV: paired gains of the selected hybrid", "",
             "| Comparator | Mean | Gain | 95% CI | p (Holm) |", "|---|---:|---:|---|---:|"]
    for name, row in output["table_iv"]["comparators"].items():
        lines.append(f"| {name} | {row['comparator_mean']:.6f} | {row['gain']:+.4f} | "
                     f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] | {row['p_holm']:.4f} |")
    lines += ["", "## Table V: reachability, oracle ceiling, repeat-purchase decomposition", "",
              "| Pool | Reachable pairs | No-reachable users | Oracle mean |",
              "|---|---:|---:|---:|"]
    for pool, row in output["table_v"]["reachability"].items():
        lines.append(f"| `{pool}` | {row['reachable_pairs']}/{row['total_pairs']} "
                     f"({row['reachable_share']*100:.1f}%) | {row['users_no_reachable']} | "
                     f"{row['oracle_mean']:.4f} |")
    lines += ["", "| Pool | Wins / ties / losses vs. initial | Gain, repeat purchases | "
              "Gain, new purchases |", "|---|---|---:|---:|"]
    for pool, row in output["table_v"]["repeat_vs_new_gain"].items():
        lines.append(f"| `{pool}` | {row['wins']} / {row['ties']} / {row['losses']} | "
                     f"{row['gain_from_repeat_purchases']:+.4f} | "
                     f"{row['gain_from_new_purchases']:+.4f} |")
    lines += ["", f"## Table VI: Qwen repair versus BPR-MF for {output['table_vi']['n_users']} "
              "sparse histories", "",
              "| Pool | Initial | BPR-MF | Repair | Difference | 95% CI |",
              "|---|---:|---:|---:|---:|---|"]
    for pool, row in output["table_vi"]["pools"].items():
        lines.append(f"| `{pool}` | {row['initial_mean']:.4f} | {row['bpr_mf_mean']:.4f} | "
                     f"{row['repair_mean']:.4f} | {row['mean']:+.4f} | "
                     f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--package-dir", type=Path, required=True)
    cli.add_argument("--data-dir", type=Path, required=True)
    cli.add_argument("--run-dir", type=Path, required=True)
    cli.add_argument("--pop", type=Path, default=pc.LOCAL / "pop-433")
    cli.add_argument("--own", type=Path, default=pc.LOCAL / "own-freq-then-pop-433")
    cli.add_argument("--output", type=Path, default=OUTPUT / "metrics.json")
    args = cli.parse_args()
    os.umask(0o077)
    package, data, ctrl = args.package_dir.resolve(), args.data_dir.resolve(), args.run_dir.resolve()
    manifest = official.read_json(ctrl / "manifest.json")
    pc.check_sources(package, ctrl, manifest)
    protocol = official.load_protocol(package, data)
    check(protocol == manifest["settings"]["protocol"], "Protocol mismatch")
    evaluator = controls.load_module("supplementary_evaluator", package / "fkn_final_evaluate.py")
    starter = evaluator.starter
    llm_dir = package / llm_official.LLM_SUBDIR
    parser = controls.load_module("supplementary_parser", llm_dir / "ranker.py").parse_ranking

    assets, profiles, history, _, users, _ = official.load_data(starter, package, data, protocol)
    pools = official.read_json(ctrl / "pools.json")
    official.validate_pools(pools, users, assets, 50)
    controls_by_user = official.read_predictions(
        evaluator, ctrl / "predictions.csv", users, assets, official.expected_methods(), pools)

    policies_by_pool, settings_seen = {}, []
    for pool, directory in zip(pc.POOLS, (args.pop, args.own), strict=True):
        rankings, settings, _audit = pc.policies(
            directory, pool, users, pools[pool], parser, manifest)
        policies_by_pool[pool] = rankings
        settings_seen.append(settings)
    check(settings_seen[0] == settings_seen[1], "Different generation settings across pools")

    # Rebuild the frozen hybrid from the already-validated Strict rankings and
    # a Recency ranking recomputed from the same pre-cutoff, as-of information.
    dev = official.read_json(H.DEV / "metrics.json")
    cfg = H.frozen_choice(dev)
    check(dev["provenance"]["source_sha256"] == H.provenance(package)["source_sha256"],
          "Source changed since development selection")
    pool = cfg["pool"]
    rec_key, qwen_key = H.components(cfg)
    ranker_module = controls.load_module("supplementary_ranker", llm_dir / "ranker.py")
    events = starter.scan_recent_events(data, protocol["cutoff"], assets)
    folder = {name: path for name, path in zip(pc.POOLS, (args.pop, args.own))}[pool]
    responses = {r["user_id"]: r for r in compare.read_jsonl(folder / "responses.jsonl")}
    orders = {qwen_key: policies_by_pool[pool][cfg["policy"]], rec_key: {}}
    for uid in users:
        response = responses[uid]
        prompt = llm_official.build_context(
            ranker_module, starter, uid, protocol["cutoff"], assets, None, profiles,
            history, pools[pool][uid], sorted(assets), events, 15,
            response["history_cap_used"])
        check(llm_official.prompt_sha256(prompt) == response["prompt_sha256"],
              "Recency input differs from Qwen's own prompt")
        orders[rec_key][uid] = prompt_recency.rank(json.loads(prompt.split("\n", 1)[1]))
    hybrid_orders = H.combine(cfg, users, pools[pool], orders)

    _, _, _, truth, scored_users, _ = official.load_data(
        starter, package, data, protocol, evaluation=True)
    check(users == scored_users, "Official users changed between loads")

    hybrid_scores = np.array([official_ndcg10(hybrid_orders[u], truth.get(u, set())) for u in users])
    comparators = {
        "recency": np.array([official_ndcg10(orders[rec_key][u], truth.get(u, set())) for u in users]),
        "qwen_strict": np.array([official_ndcg10(policies_by_pool[pool][pc.STRICT][u],
                                                  truth.get(u, set())) for u in users]),
        "initial_h": np.array([official_ndcg10(controls_by_user[f"{pool}/{pc.INITIAL}"][u],
                                                truth.get(u, set())) for u in users]),
        "bpr_mf": np.array([official_ndcg10(controls_by_user[f"{pool}/{pc.BPR}"][u],
                                            truth.get(u, set())) for u in users]),
        "latest_buy": np.array([official_ndcg10(controls_by_user["latest_buy"][u],
                                                truth.get(u, set())) for u in users]),
        "latest_buy_or_sell": np.array([official_ndcg10(controls_by_user["latest_buy_or_sell"][u],
                                                         truth.get(u, set())) for u in users]),
    }
    rng_bootstrap = np.random.default_rng(pc.SEED)
    rng_sign = np.random.default_rng(SIGN_SEED)
    iv = table_iv(users, hybrid_scores, comparators, rng_bootstrap, rng_sign)

    v_reach = table_v(users, pools, truth)
    v_split = repeat_vs_new(users, pools, policies_by_pool, controls_by_user, history, truth)

    cutoff = datetime.date.fromisoformat(protocol["cutoff"])
    event_counts = read_pre_cutoff_buy_events(data, cutoff, set(assets))
    rng_vi = np.random.default_rng(pc.SEED)
    vi = table_vi(users, event_counts, controls_by_user, policies_by_pool, truth, rng_vi)

    output = dict(
        metric="mean nDCG@10", users=len(users), hybrid_method=cfg["method"],
        hybrid_mean=float(hybrid_scores.mean()),
        table_iv=dict(comparators=iv, note="p_raw: two-sided sign-flip permutation, "
                      f"{SIGN_DRAWS} draws seed {SIGN_SEED}; p_holm: Holm step-down over "
                      "these six tests."),
        table_v=dict(reachability=v_reach, repeat_vs_new_gain=v_split,
                    total_target_pairs=sum(v["total_pairs"] for v in v_reach.values()) // len(pc.POOLS)),
        table_vi=vi,
        sources=dict(controls_commit=manifest["code_commit"],
                    pop_sha256=official.sha256(args.pop / "responses.jsonl"),
                    own_sha256=official.sha256(args.own / "responses.jsonl")),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    official.write_json(args.output, output)
    write_markdown(args.output.with_suffix(".md"), output)
    print("Table IV (vs hybrid):")
    for name, row in iv.items():
        print(f"  {name:20s} mean={row['comparator_mean']:.6f} gain={row['gain']:+.4f} "
              f"[{row['ci_low']:+.4f},{row['ci_high']:+.4f}] p_holm={row['p_holm']:.4f}")
    print("Table V:", v_reach, v_split)
    print("Table VI:", vi)


if __name__ == "__main__":
    main()

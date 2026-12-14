"""Three analyses the paper's own external review asked for, computed from
already-validated inputs.

1. Recency's own gain over each pool's initial order (P and H), so the
   headline P-versus-H pattern is shown to not be specific to Qwen.
2. A Recency + Initial-H fusion control at the selected hybrid's weight,
   with no Qwen component at all, to isolate what Qwen adds beyond simply
   combining Recency with the unranked candidate order.
3. A validity breakdown of Repair relative to Strict: how often Repair only
   recovers a response Strict discarded, how often it leaves a valid Strict
   response untouched, and how often it changes a valid Strict response for
   the worse -- the three cases the review asked to be told apart.

Run python -m project.evaluation.review_followup from the repository root,
with the same --pop/--own arguments as paired_comparison.py.
"""
import argparse
import os
from pathlib import Path

import numpy as np

from project.algorithms import controls, prompt_recency, rank_fusion, rerank
from project.evaluation import compare, hybrid as H, llm_official, official
from project.evaluation import paired_comparison as pc
from project.evaluation import supplementary as S
from project.evaluation.paired_comparison import check

OUTPUT = pc.PROJECT / "results/final/review-followup-433"


def recency_orders(starter, ranker_module, pool, directory, protocol, assets,
                   profiles, history, candidates, events):
    """Recompute Recency for one pool, checked against the Qwen prompt it ranks."""
    responses = {r["user_id"]: r for r in compare.read_jsonl(directory / "responses.jsonl")}
    orders = {}
    for uid, candidate_list in candidates.items():
        response = responses[uid]
        prompt = llm_official.build_context(
            ranker_module, starter, uid, protocol["cutoff"], assets, None, profiles,
            history, candidate_list, sorted(assets), events, 15,
            response["history_cap_used"])
        check(llm_official.prompt_sha256(prompt) == response["prompt_sha256"],
              f"Recency input for {pool} differs from Qwen's own prompt")
        import json
        orders[uid] = prompt_recency.rank(json.loads(prompt.split("\n", 1)[1]))
    return orders


def repair_validity_breakdown(users, fell_back, strict_orders, repair_orders,
                              scores_strict, scores_repair):
    """Three disjoint groups, keyed on the parser's own fallback flag per user:
    recovered-from-fallback, unchanged-when-valid, and valid-but-changed, the
    last split by whether Repair helped/tied or hurt relative to Strict.
    """
    recovered = unchanged = improved = degraded = 0
    for uid in users:
        if fell_back[uid]:
            recovered += 1
            continue
        if strict_orders[uid] == repair_orders[uid]:
            unchanged += 1
        elif scores_repair[uid] >= scores_strict[uid] - 1e-12:
            improved += 1
        else:
            degraded += 1
    check(recovered + unchanged + improved + degraded == len(users), "Partition must cover every user")
    return dict(recovered_from_fallback=recovered, valid_unchanged=unchanged,
               valid_changed_improved_or_tied=improved, valid_changed_degraded=degraded)


def write_markdown(path, output):
    lines = ["# Review follow-up: non-LLM controls and a repair validity audit", "",
             f"Over all {output['users']} official users.", "",
             "## Recency alone already shows the P/H pattern", "",
             "| Pool | Initial | Recency | Gain | 95% CI |",
             "|---|---:|---:|---:|---|"]
    for pool in ("pop", "own_freq_then_pop"):
        row = output["recency_gain_over_initial"][pool]
        lines.append(f"| `{pool}` | {row['initial_mean']:.6f} | {row['recency_mean']:.6f} | "
                     f"{row['mean']:+.4f} | [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] |")
    contrast = output["recency_gain_over_initial"]["pop_minus_own_contrast"]
    lines += ["", f"Difference of Recency's own gains, P minus H: **{contrast['mean']:+.4f}** "
                  f"(95% CI [{contrast['ci_low']:+.4f}, {contrast['ci_high']:+.4f}]). "
                  "No Qwen call is involved in this contrast.", "",
              "## A fusion control with no Qwen component", ""]
    fc = output["fusion_control_no_qwen"]
    lines += [f"Recency + Initial-H fused at the selected weight "
              f"({fc['weight']}/{100-fc['weight']}), with the Qwen component "
              "replaced by the pool's own unranked order:", "",
              "| Method | Mean nDCG@10 |", "|---|---:|",
              f"| Recency alone | {fc['recency_alone_mean']:.6f} |",
              f"| Recency + Initial H fusion (no Qwen) | {fc['no_qwen_fusion_mean']:.6f} |",
              f"| Real hybrid (Recency + Qwen Strict) | {fc['real_hybrid_mean']:.6f} |", "",
              "| Contrast | Gain | 95% CI |", "|---|---:|---|"]
    qc = fc["qwen_contribution_over_no_qwen_fusion"]
    nc = fc["no_qwen_fusion_over_recency_alone"]
    lines.append(f"| Real hybrid minus no-Qwen fusion | {qc['mean']:+.4f} | "
                 f"[{qc['ci_low']:+.4f}, {qc['ci_high']:+.4f}] |")
    lines.append(f"| No-Qwen fusion minus Recency alone | {nc['mean']:+.4f} | "
                 f"[{nc['ci_low']:+.4f}, {nc['ci_high']:+.4f}] |")
    lines += ["", "## Repair validity breakdown (Strict valid vs. fallback)", "",
              "| Pool | Recovered from fallback | Valid, unchanged | Valid, changed "
              "(improved/tied) | Valid, changed (degraded) |",
              "|---|---:|---:|---:|---:|"]
    for pool in ("pop", "own_freq_then_pop"):
        row = output["repair_validity_breakdown"][pool]
        lines.append(f"| `{pool}` | {row['recovered_from_fallback']} | {row['valid_unchanged']} | "
                     f"{row['valid_changed_improved_or_tied']} | {row['valid_changed_degraded']} |")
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
    evaluator = controls.load_module("followup_evaluator", package / "fkn_final_evaluate.py")
    starter = evaluator.starter
    llm_dir = package / llm_official.LLM_SUBDIR
    ranker_module = controls.load_module("followup_ranker", llm_dir / "ranker.py")
    parser = ranker_module.parse_ranking

    assets, profiles, history, _, users, _ = official.load_data(starter, package, data, protocol)
    pools = official.read_json(ctrl / "pools.json")
    official.validate_pools(pools, users, assets, 50)
    controls_by_user = official.read_predictions(
        evaluator, ctrl / "predictions.csv", users, assets, official.expected_methods(), pools)

    policies_by_pool, fallback_flags_by_pool = {}, {}
    for pool, directory in zip(pc.POOLS, (args.pop, args.own), strict=True):
        rankings, _settings, audit = pc.policies(
            directory, pool, users, pools[pool], parser, manifest)
        policies_by_pool[pool] = rankings
        # Recompute each user's own fallback flag with the same function
        # policies() uses internally, so the per-user flags are authoritative
        # and their count must equal the aggregate policies() already verified.
        responses = {r["user_id"]: r for r in compare.read_jsonl(directory / "responses.jsonl")}
        flags = {}
        for uid in users:
            _, fell_back = rerank.apply(responses[uid].get("raw_response"), pools[pool][uid], parser)
            flags[uid] = fell_back
        check(sum(flags.values()) == audit["strict_fallbacks"],
              f"{pool}: recomputed fallback count disagrees with policies()")
        fallback_flags_by_pool[pool] = flags

    _, _, _, truth, scored_users, _ = official.load_data(
        starter, package, data, protocol, evaluation=True)
    check(users == scored_users, "Official users changed between loads")

    events = starter.scan_recent_events(data, protocol["cutoff"], assets)
    recency_by_pool = {}
    for pool, directory in zip(pc.POOLS, (args.pop, args.own), strict=True):
        recency_by_pool[pool] = recency_orders(
            starter, ranker_module, pool, directory, protocol, assets,
            profiles, history, pools[pool], events)

    def score(orders):
        return np.array([S.official_ndcg10(orders[u], truth.get(u, set())) for u in users])

    rng = np.random.default_rng(pc.SEED)

    # 1. Recency's own gain over each pool's initial order.
    recency_gain = {}
    for pool in pc.POOLS:
        initial = score(controls_by_user[f"{pool}/{pc.INITIAL}"])
        recency = score(recency_by_pool[pool])
        recency_gain[pool] = dict(recency_mean=float(recency.mean()),
                                  initial_mean=float(initial.mean()),
                                  **S.bootstrap_ci(recency - initial, rng))
    recency_gain["pop_minus_own_contrast"] = S.bootstrap_ci(
        (score(recency_by_pool["pop"]) - score(controls_by_user["pop/" + pc.INITIAL]))
        - (score(recency_by_pool["own_freq_then_pop"])
           - score(controls_by_user["own_freq_then_pop/" + pc.INITIAL])), rng)

    # 2. Recency + Initial-H fusion control: no Qwen at all, same weight as the
    #    selected hybrid, isolating what Qwen adds beyond fusing Recency with
    #    the unranked order.
    dev = official.read_json(H.DEV / "metrics.json")
    cfg = H.frozen_choice(dev)
    hybrid_pool = cfg["pool"]
    weight = cfg["recency_pct"]
    no_qwen_orders = {u: rank_fusion.fuse(pools[hybrid_pool][u], recency_by_pool[hybrid_pool][u],
                                          controls_by_user[f"{hybrid_pool}/{pc.INITIAL}"][u], weight)
                      for u in users}
    rec_key, qwen_key = H.components(cfg)
    real_hybrid_orders = {u: rank_fusion.fuse(pools[hybrid_pool][u], recency_by_pool[hybrid_pool][u],
                                              policies_by_pool[hybrid_pool][cfg["policy"]][u], weight)
                          for u in users}
    no_qwen_scores, real_scores = score(no_qwen_orders), score(real_hybrid_orders)
    recency_scores = score(recency_by_pool[hybrid_pool])
    fusion_control = dict(
        weight=weight, pool=hybrid_pool,
        no_qwen_fusion_mean=float(no_qwen_scores.mean()),
        real_hybrid_mean=float(real_scores.mean()),
        recency_alone_mean=float(recency_scores.mean()),
        qwen_contribution_over_no_qwen_fusion=S.bootstrap_ci(real_scores - no_qwen_scores, rng),
        no_qwen_fusion_over_recency_alone=S.bootstrap_ci(no_qwen_scores - recency_scores, rng))

    # 3. Repair validity breakdown: recovered-from-fallback / unchanged-when-valid
    #    / changed-but-improved-or-tied / changed-and-degraded.
    breakdown = {}
    for pool in pc.POOLS:
        strict_scores = dict(zip(users, score(policies_by_pool[pool][pc.STRICT])))
        repair_scores = dict(zip(users, score(policies_by_pool[pool][pc.REPAIR])))
        breakdown[pool] = repair_validity_breakdown(
            users, fallback_flags_by_pool[pool],
            policies_by_pool[pool][pc.STRICT], policies_by_pool[pool][pc.REPAIR],
            strict_scores, repair_scores)

    output = dict(
        users=len(users),
        recency_gain_over_initial=recency_gain,
        fusion_control_no_qwen=fusion_control,
        repair_validity_breakdown=breakdown,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    official.write_json(args.output, output)
    write_markdown(args.output.with_suffix(".md"), output)
    print("Recency gain over initial:", recency_gain)
    print("Fusion control (no Qwen):", fusion_control)
    print("Repair validity breakdown:", breakdown)



if __name__ == "__main__":
    main()

"""Explore Recency/Qwen hybrids on D300, then score one frozen hybrid on FKN 433.

Run from the repository root. See project/reports/hybrid.md for the two commands.
"""
import argparse
import csv
import json
import os
import platform
from pathlib import Path

import numpy as np

from project.algorithms import controls, prompt_recency, rank_fusion, rerank
from project.evaluation import compare, llm_official, official, paired_comparison as pc
from project.evaluation.paired_comparison import check

DEV = pc.PROJECT / "results/development/hybrid-d300"
FINAL = pc.PROJECT / "results/final/hybrid-433"
RECENCY = "prompt_recency"
PCT = (90, 70, 50, 30)
DEV_CUTOFF = "2021-06-01"
D300_SOURCE = controls.ROOT / "session3-retrieval/results/metrics_d300.json"
POLICIES = {pc.STRICT: "llm_provided", pc.REPAIR: "llm_repaired"}


def canonical_name(key):
    """Translate the two Session 3 policy labels, including the CBF control."""
    return key.replace("/llm_provided", "/llm_strict").replace("/llm_repaired", "/llm_repair")


def configurations():
    return {
        f"{pool}/hybrid_{policy.removeprefix('llm_')}_r{w}_q{100-w}":
        dict(pool=pool, policy=policy, recency_pct=w, qwen_pct=100-w)
        for pool in pc.POOLS for policy in POLICIES for w in PCT
    }


def select_hybrid(summaries):
    """Only grid entries participate. Refuse an unresolved tie for first."""
    grid = configurations()
    values = {k: summaries[k]["mean"] for k in grid}
    check(all(np.isfinite(v) for v in values.values()), "Non-finite D300 score")
    best = max(values, key=values.get)
    check(list(values.values()).count(values[best]) == 1, "Tied D300 hybrids need timing")
    return dict(method=best, **grid[best], d300_mean=values[best])


def components(config):
    return [config["pool"] + "/" + m for m in (RECENCY, config["policy"])]


def combine(config, users, candidates, orders):
    rec, qwen = components(config)
    return {u: rank_fusion.fuse(candidates[u], orders[rec][u], orders[qwen][u],
                                config["recency_pct"]) for u in users}


def provenance(pkg):
    sources = [Path(__file__), Path(rank_fusion.__file__), Path(prompt_recency.__file__),
               Path(rerank.__file__), Path(controls.__file__), Path(pc.__file__),
               Path(official.__file__), Path(llm_official.__file__), Path(compare.__file__),
               controls.ROOT / "session2-ranker/repair.py",
               controls.ROOT / "session3-retrieval/pools.py"]
    return dict(base_commit="951ec0af6bb3204f6d206f28544de730360ce36e",
                python=platform.python_version(), numpy=np.__version__,
                source_sha256={str(p.relative_to(controls.ROOT)): official.sha256(p)
                               for p in sources},
                package_sha256={f: official.sha256(pkg / f) for f in
                                ("fkn_final_evaluate.py", "far_trans_starter/starter.py",
                                 "far_trans_llm_baselines/ranker.py", "protocol.json")})


def read_development(src, data, evaluator, ranker):
    """Rebuild pools and prompt recency using only inputs before the June cutoff."""
    starter = evaluator.starter
    saved = official.read_json(D300_SOURCE)
    check(official.read_json(src / "results.json") == saved, "D300 source mismatch")
    assets, profiles, history, truth, _, _ = starter.load_data(data, DEV_CUTOFF, 0)
    users = starter.select_users(profiles, history, "warm", 300, None)
    check(len(users) == len(set(users)) == 300 and len(assets) == 767 and not truth,
          "D300 inputs")
    pools, baselines = controls.build(starter, data, DEV_CUTOFF, users, assets,
                                      profiles, history, 50)
    official.validate_pools(pools, users, assets, 50)
    archive = official.read_predictions(evaluator, src / "results_predictions.csv",
                                         users, assets, saved["metrics"], pools)
    check(all(archive[k] == v for k, v in baselines.items()), "Baseline mismatch")
    # Oracle rows use labels. Never include these in any scoring or selection set.
    orders = {canonical_name(k): v for k, v in archive.items() if not k.endswith("/ceiling")}
    events = starter.scan_recent_events(data, DEV_CUTOFF, assets)
    input_files = ["results.json", "results_predictions.csv"]
    audits = {}
    for pool in pc.POOLS:
        location = src / pool
        input_files.extend(pool + "/" + f for f in
                           ("pools.json", "generation_meta.json", "responses.jsonl"))
        spec = official.read_json(location / "pools.json")
        check(spec["pool"] == pool and spec["candidate_count"] == 50
              and spec["users"] == users and spec["pool_ids"] == pools[pool],
              f"{pool}: wrong candidate order")
        check(official.read_json(location / "generation_meta.json") ==
              saved["generation_meta"][pool], f"{pool}: generation metadata")
        rows = compare.read_jsonl(location / "responses.jsonl")
        check([r["user_id"] for r in rows] == users, f"{pool}: response coverage")
        recent = {}
        fallbacks = 0
        for u, row in zip(users, rows, strict=True):
            candidates = pools[pool][u]
            check(row["pool"] == pool, "Wrong response pool")
            produced, fallback = rerank.apply(row["raw_response"], candidates,
                                               ranker.parse_ranking)
            fallbacks += int(fallback)
            for policy, old in POLICIES.items():
                check(produced[policy] == archive[pool + "/" + old][u],
                      f"{pool}: {policy} response mismatch")
            prompt = llm_official.build_context(
                ranker, starter, u, DEV_CUTOFF, assets, None, profiles, history,
                candidates, sorted(assets), events, 15, len(history[u]))
            recent[u] = prompt_recency.rank(json.loads(prompt.split("\n", 1)[1]))
        orders[pool + "/" + RECENCY] = recent
        audits[pool] = dict(strict_fallbacks=fallbacks, responses=len(rows),
                            generation_failed=sum(bool(r.get("generation_failed")) for r in rows))
    hashes = {f: official.sha256(src / f) for f in input_files}
    return users, pools, orders, saved, dict(sha256=hashes, pools=audits)


def summarize(users, truth, orders, grid, starter, extra=()):
    nonempty = np.array([bool(truth.get(u)) for u in users])
    arrays = {name: np.array([starter.ndcg10(rows[u], truth.get(u, set())) for u in users])
              for name, rows in orders.items()}
    draws = np.random.default_rng(pc.SEED).integers(0, len(users), (pc.DRAWS, len(users)))
    scores = {name: dict(**pc.interval(v, draws), nonempty_mean=float(v[nonempty].mean()))
              for name, v in arrays.items()}
    contrasts = {}
    for name, config in grid.items():
        contrasts[name] = {}
        for ref in [*components(config), *extra]:
            delta = arrays[name] - arrays[ref]
            contrasts[name][ref] = dict(
                **pc.interval(delta, draws),
                wins=int(sum(delta > 1e-12)), losses=int(sum(delta < -1e-12)),
                ties=int(sum(abs(delta) <= 1e-12)),
                changed_lists=sum(orders[name][u] != orders[ref][u] for u in users))
    return dict(users=len(users), nonempty=int(nonempty.sum()), metric="mean nDCG@10",
                bootstrap=dict(unit="user", draws=pc.DRAWS, seed=pc.SEED,
                               interval="95% pointwise paired percentile, unadjusted"),
                scores=scores, hybrid_minus=contrasts)


def development(args, evaluator):
    ranker = controls.load_module("hybrid_ranker", args.package_dir /
                                  llm_official.LLM_SUBDIR / "ranker.py")
    users, pools, orders, saved, audit = read_development(
        args.archive, args.data_dir, evaluator, ranker)
    grid = configurations()
    for name, cfg in grid.items():
        orders[name] = combine(cfg, users, pools[cfg["pool"]], orders)
    local = pc.LOCAL / "hybrid-d300"
    local.mkdir(parents=True, exist_ok=True)
    path = local / "predictions.csv"
    official.write_predictions(path, {k: orders[k] for k in grid}, users)

    starter = evaluator.starter
    _, _, _, truth, end, _ = starter.load_data(args.data_dir, DEV_CUTOFF, 30)
    summary = summarize(users, truth, orders, grid, starter, ["latest_buy_or_sell"])
    check(end == "2021-07-01" and summary["nonempty"] == 38, "D300 labels")
    scores = summary["scores"]
    for key, metrics in saved["metrics"].items():
        if key.endswith("/ceiling"):
            continue
        name = canonical_name(key)
        np.testing.assert_allclose(scores[name]["mean"], metrics["ndcg_at_10"], rtol=0, atol=1e-12)
    best = select_hybrid(scores)
    summary.update(stage="development", cutoff=DEV_CUTOFF, end_exclusive=end,
                   development_commit="8a2ceb8873bf9712a579f71f2b7c335713350630",
                   protocol_hash=saved["protocol_hash"], grid=grid, selected_hybrid=best,
                   best_overall=max(scores, key=lambda k: scores[k]["mean"]),
                   predictions_sha256=official.sha256(path), inputs=audit,
                   provenance=provenance(args.package_dir))
    official.write_json(DEV / "metrics.json", summary)
    with (DEV / "grid.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["pool", "policy", "recency_pct", "qwen_pct", "ndcg_at_10",
                         "nonempty_mean", "delta_recency", "delta_qwen", "selected_hybrid"])
        for name, cfg in grid.items():
            diff = summary["hybrid_minus"][name]
            writer.writerow([cfg["pool"], cfg["policy"], cfg["recency_pct"], cfg["qwen_pct"],
                             scores[name]["mean"], scores[name]["nonempty_mean"],
                             *(diff[k]["mean"] for k in components(cfg)), name == best["method"]])
    print("Selected hybrid", best)
    print("Best development method", summary["best_overall"], scores[summary["best_overall"]])


def frozen_choice(dev):
    check(dev["stage"] == "development" and dev["users"] == 300 and dev["nonempty"] == 38
          and dev["cutoff"] == DEV_CUTOFF and dev["end_exclusive"] == "2021-07-01"
          and dev["grid"] == configurations(), "Unexpected selection protocol")
    cfg = select_hybrid(dev["scores"])
    check(cfg == dev["selected_hybrid"], "Selection is not the D300 hybrid winner")
    return cfg


def evaluate_frozen(args, evaluator, protocol):
    """Rebuild the selected hybrid from its original controls and logged prompts."""
    selection = DEV / "metrics.json"
    dev = official.read_json(selection)
    cfg = frozen_choice(dev)
    check(dev["provenance"]["source_sha256"] == provenance(args.package_dir)["source_sha256"],
          "Source changes since development")
    pool, name = cfg["pool"], cfg["method"]
    pkg, data, ctrl = args.package_dir, args.data_dir, args.run_dir
    starter = evaluator.starter
    manifest = official.read_json(ctrl / "manifest.json")
    pc.check_sources(pkg, ctrl, manifest)
    assets, profiles, history, _, users, _ = official.load_data(starter, pkg, data, protocol)
    pools = official.read_json(ctrl / "pools.json")
    official.validate_pools(pools, users, assets, 50)
    candidates = pools[pool]
    baseline = "latest_buy_or_sell"
    controls_file = ctrl / "predictions.csv"
    control_orders = official.read_predictions(evaluator, controls_file, users, assets,
                                               official.expected_methods(), pools)
    orders = {key: control_orders[key] for key in
              (baseline, pool + "/" + pc.INITIAL, pool + "/" + pc.BPR)}
    folder = pc.LOCAL / (pool.replace("_", "-") + "-433")
    ranker = controls.load_module("hybrid_ranker", pkg / llm_official.LLM_SUBDIR / "ranker.py")
    policies, _, audit = pc.policies(folder, pool, users, candidates, ranker.parse_ranking, manifest)
    recency_key, qwen_key = components(cfg)
    orders[qwen_key] = policies[cfg["policy"]]
    orders[recency_key] = {}
    events = starter.scan_recent_events(data, protocol["cutoff"], assets)
    responses = compare.read_jsonl(folder / "responses.jsonl")
    for uid, response in zip(users, responses, strict=True):
        prompt = llm_official.build_context(
            ranker, starter, uid, protocol["cutoff"], assets, None, profiles, history,
            candidates[uid], sorted(assets), events, 15, response["history_cap_used"])
        check(llm_official.prompt_sha256(prompt) == response["prompt_sha256"],
              "Pre-cutoff Recency input differs from the prompt supplied to Qwen")
        orders[recency_key][uid] = prompt_recency.rank(json.loads(prompt.split("\n", 1)[1]))
    orders[name] = combine(cfg, users, candidates, orders)
    local = pc.LOCAL / "hybrid-433"
    local.mkdir(parents=True, exist_ok=True)
    path = local / "predictions.csv"
    official.write_predictions(path, {name: orders[name]}, users)
    check(official.read_predictions(evaluator, path, users, assets, [name], pools)[name]
          == orders[name], "Hybrid CSV mismatch")

    _, _, _, truth, scored_users, _ = official.load_data(starter, pkg, data, protocol, evaluation=True)
    check(users == scored_users, "Official users changed")
    values, cli_mean = pc.evaluate_csv(pkg, data, path, name, users, truth, evaluator, assets)
    np.testing.assert_allclose(values, [starter.ndcg10(orders[name][u], truth[u]) for u in users],
                               rtol=0, atol=1e-12)
    summary = summarize(users, truth, orders, {name: cfg}, starter,
                        [pool + "/" + pc.INITIAL, pool + "/" + pc.BPR, baseline])
    summary.update(stage="official exploratory follow-up", cutoff=protocol["cutoff"],
                   end_exclusive=protocol["end_exclusive"], selected_hybrid=cfg,
                   development_sha256=official.sha256(selection), generation_audit=audit,
                   controls_sha256=official.sha256(controls_file), controls_commit=manifest["code_commit"],
                   predictions_sha256=official.sha256(path), evaluator_ndcg_at_10=cli_mean,
                   provenance=provenance(pkg))
    official.write_json(FINAL / "metrics.json", summary)
    print("Validated single hybrid", name, cli_mean)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "official"))
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=pc.LOCAL / "d300-session3")
    parser.add_argument("--run-dir", type=Path, default=pc.LOCAL / "controls-433")
    args = parser.parse_args()
    os.umask(0o077)
    args.package_dir = args.package_dir.resolve()
    protocol = official.load_protocol(args.package_dir, args.data_dir)
    evaluator = controls.load_module("hybrid_evaluator", args.package_dir / "fkn_final_evaluate.py")
    if args.stage == "development":
        development(args, evaluator)
    else:
        evaluate_frozen(args, evaluator, protocol)


if __name__ == "__main__":
    main()

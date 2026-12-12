"""Reuse Arman's Session 3 pools and BPR without changing their definitions."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


poolmod = load_module("session3_pools", ROOT / "session3-retrieval/pools.py")
mf = load_module("session3_mf", ROOT / "session3-retrieval/mf.py")
POOL_NAMES = poolmod.NAMES
BASELINES = ("popularity", "cbf", "latest_buy", "latest_buy_or_sell")


def build(starter, data_dir, cutoff, users, assets, profiles, history, size):
    """Build all five pools and four controls using strictly historical inputs."""
    features = {isin: starter.tokens(row) for isin, row in assets.items()}
    pop = starter.popularity_scores(history, assets)
    events = starter.scan_recent_events(data_dir, cutoff, assets)
    contexts, baseline = starter.contexts_for(
        users, assets, profiles, history, features, pop, cutoff, size, False)
    recent = starter.recency_rankings(contexts, pop, events)
    for uid in users:
        baseline[uid].update(recent[uid])
    rankings = {name: {uid: baseline[uid][name] for uid in users}
                for name in BASELINES}
    pools = {name: {} for name in POOL_NAMES}
    for uid in users:
        cbf_order, pop_order, _ = poolmod.orders_for(
            starter, history[uid], features, pop, assets)
        buys = [(t, i) for t, i, kind in events.get(uid, ()) if kind == "Buy"]
        built = poolmod.build(history[uid], assets, cbf_order, pop_order, buys, size)
        for name in POOL_NAMES:
            pools[name][uid] = built[name]
    return pools, rankings


def rank(model, users, pools, rankings):
    """Use one fitted model across all pools; keep the exact matched control."""
    cold = {}
    for name, candidates in pools.items():
        rankings[f"{name}/initial_order_first10"] = {
            uid: candidates[uid][:10] for uid in users}
        ranked = {uid: mf.rank_pool(model, uid, candidates[uid]) for uid in users}
        rankings[f"{name}/bpr_mf"] = {uid: ranked[uid][0] for uid in users}
        cold[name] = sum(ranked[uid][1] for uid in users)
    return cold

"""Generate LLM rerankings for one official-protocol candidate pool.

Candidates are not rebuilt here. They are read from the completed controls
run and bound by SHA-256, so the LLM sees byte-identical candidates in
byte-identical order to the `initial_order_first10` and `bpr_mf` controls.
That is the condition the whole comparison rests on.

Generation never receives evaluation labels: the protocol is loaded with a
zero-day horizon and the loader refuses to proceed if truth is present.
Scoring happens in `compare.py`, after these responses are frozen.

Cache identity is the set of things that change a generation -- model,
revision, device, dtype, decoding settings and the per-user prompt -- and
deliberately not the NumPy or Python version, so one set of generations can
be analysed on another machine without being regenerated.
"""

import argparse
import datetime
import hashlib
import json
import platform
import time
from pathlib import Path

from project.algorithms import controls
from project.evaluation import official

# The official package ships its own copy of the LLM baselines. `ranker.py` and
# `runtime.py` are byte-identical to the course repository, but `data_adapter.py`
# is not, so the package copy is the defensible one for an official run.
LLM_SUBDIR = "far_trans_llm_baselines"


def prompt_sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def asset_record(isin, assets, features):
    return {"id": isin, "name": assets[isin]["assetName"],
            "attributes": features[isin],
            "metadata_timestamp": assets[isin]["timestamp"]}


def build_context(ranker, starter, uid, cutoff, assets, features, profiles,
                  history, candidates, eligible_sorted, events, history_events,
                  history_cap):
    """The provided prompt, with the buy history capped at `history_cap` assets.

    `prompt_payload` renders `buy_history_counts` from the history argument and
    caps only the recent events, so a customer with a long enough history cannot
    be generated for at all under the fixed 8192-token budget. Capping that
    argument is the one lever that shrinks the prompt without touching the
    candidates under test. The full history is used whenever it fits, so a user
    who fits receives the provided prompt unchanged; the cap actually used is
    recorded per user.
    """
    counts = history.get(uid, {})
    kept = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:history_cap]
    context = {
        "user_id": uid, "cutoff": cutoff,
        "profile": starter.profile_context(profiles[uid]),
        "candidate_assets": [{"id": isin} for isin in candidates],
        "eligible_asset_ids": eligible_sorted,
    }
    return ranker.build_prompt(context, assets, dict(kept), events.get(uid, ()),
                               history_events, None)


def generate_within_budget(generator, build, full_cap, max_new_tokens):
    """Generate, halving the history cap until the prompt fits the budget.

    The runtime raises before calling the model, so a retry costs nothing.
    Returns the result and the cap that was actually used.
    """
    cap = full_cap
    while True:
        try:
            return generator.generate(build(cap), max_new_tokens=max_new_tokens), cap
        except ValueError:
            if cap == 0:
                raise
            cap = cap // 2


def load_candidates(run_dir, pool, users, assets, size):
    """Read and validate the saved pool, and bind the file it came from."""
    path = run_dir / "pools.json"
    pools = official.read_json(path)
    official.validate_pools(pools, users, assets, size)
    if pool not in pools:
        raise ValueError(f"Run directory has no pool {pool}")
    manifest = official.read_json(run_dir / "manifest.json")
    if manifest["artifacts_sha256"]["pools.json"] != official.sha256(path):
        raise ValueError("pools.json does not match its manifest hash")
    return pools[pool], official.sha256(path), manifest["settings"]["protocol_sha256"]


def run(args):
    protocol = official.load_protocol(args.package_dir, args.data_dir)
    evaluator = controls.load_module("official_evaluator",
                                     args.package_dir / "fkn_final_evaluate.py")
    starter = evaluator.starter
    ranker = controls.load_module("provided_ranker", args.llm_dir / "ranker.py")
    assets, profiles, history, _, users, _ = official.load_data(
        starter, args.package_dir, args.data_dir, protocol)
    candidates, pools_sha, protocol_sha = load_candidates(
        args.run_dir, args.pool, users, assets, args.candidate_count)

    features = {isin: starter.tokens(row) for isin, row in assets.items()}
    events = starter.scan_recent_events(args.data_dir, protocol["cutoff"], assets)
    eligible_sorted = sorted(assets)
    builders = {uid: (lambda cap, uid=uid: build_context(
        ranker, starter, uid, protocol["cutoff"], assets, features, profiles,
        history, candidates[uid], eligible_sorted, events, args.history_events, cap))
        for uid in users}
    full_caps = {uid: len(history.get(uid, {})) for uid in users}

    identity = {
        "protocol_sha256": protocol_sha, "pool": args.pool,
        "pools_sha256": pools_sha, "candidate_count": args.candidate_count,
        "model": args.model, "revision": args.revision, "device": args.device,
        "max_new_tokens": args.max_new_tokens, "history_events": args.history_events,
        "history_cap": "full history, halved only to fit the context budget",
        "decoding": "greedy",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    identity_path = args.output_dir / "identity.json"
    if identity_path.exists():
        saved = official.read_json(identity_path)
        if saved != identity:
            raise ValueError("Generation settings differ from this output directory; "
                             "use a new directory rather than mixing generations")
    else:
        official.write_json(identity_path, identity)

    responses_path = args.output_dir / "responses.jsonl"
    done = {}
    if responses_path.exists():
        for line in responses_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["user_id"]] = row
    pending = [uid for uid in users if uid not in done]
    print(f"pool {args.pool}: {len(users)} official users, {len(pending)} to generate")
    if args.prepare_only:
        with (args.output_dir / "prompts.jsonl").open("w", encoding="utf-8") as stream:
            for uid in users:
                prompt = builders[uid](full_caps[uid])
                stream.write(json.dumps({"user_id": uid, "pool": args.pool,
                                         "prompt_sha256": prompt_sha256(prompt),
                                         "stage": "prepare_only_no_inference",
                                         "prompt": prompt}, ensure_ascii=False) + "\n")
        print("prompts written; no model was called")
        return

    runtime = controls.load_module("provided_runtime", args.llm_dir / "runtime.py")
    generator = runtime.LoggedGenerator(
        runtime.LocalGenerator(args.model, args.revision, args.device, False),
        args.output_dir)
    started = time.perf_counter()
    with responses_path.open("a", encoding="utf-8") as stream:
        for index, uid in enumerate(pending, 1):
            result, cap = generate_within_budget(
                generator, builders[uid], full_caps[uid], args.max_new_tokens)
            stream.write(json.dumps({
                "user_id": uid, "pool": args.pool,
                "raw_response": result["text"],
                "prompt_sha256": prompt_sha256(builders[uid](cap)),
                "history_cap_used": cap, "history_truncated": cap < full_caps[uid],
                "input_tokens": result["input_tokens"],
                "output_tokens": result["output_tokens"],
                "seconds": result["seconds"]}, ensure_ascii=False) + "\n")
            stream.flush()
            if index % 10 == 0 or index == len(pending):
                elapsed = (time.perf_counter() - started) / 60
                rate = elapsed / index
                print(f"  {index}/{len(pending)}  {elapsed:.1f} min elapsed, "
                      f"~{rate * (len(pending) - index):.0f} min left", flush=True)

    rows = [json.loads(line) for line in
            responses_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if {row["user_id"] for row in rows} != set(users):
        raise ValueError("Generations do not cover the official user set exactly")
    official.write_json(args.output_dir / "generation_meta.json", {
        "identity": identity, "runtime": generator.metadata,
        "users": len(users), "resumed_from": len(done),
        "generated_now": len(pending),
        "truncated_users": sum(row["history_truncated"] for row in rows),
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "output_tokens": sum(row["output_tokens"] for row in rows),
        "generation_seconds": sum(row["seconds"] for row in rows),
        "wall_seconds_this_run": time.perf_counter() - started,
        "environment": {"python": platform.python_version(),
                        "system": platform.system(), "machine": platform.machine()},
        "finished_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
    })
    print(f"pool {args.pool}: {len(users)} generations complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="completed controls run holding pools.json")
    parser.add_argument("--pool", required=True, choices=list(controls.POOL_NAMES))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--llm-dir", type=Path,
                        help="defaults to the official package's LLM baselines")
    parser.add_argument("--candidate-count", type=int, default=50)
    parser.add_argument("--history-events", type=int, default=15)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--prepare-only", action="store_true",
                        help="write prompts and exit without calling any model")
    args = parser.parse_args()
    if args.llm_dir is None:
        args.llm_dir = args.package_dir / LLM_SUBDIR
    try:
        run(args)
    except (ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

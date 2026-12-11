#!/usr/bin/env python3
"""Test the Session 2 BPR-guided ranker and course LLM encoder on a fixed warm-user cohort."""

import argparse
import csv
from datetime import date
from hashlib import file_digest
import math
import os
import platform
import sys
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from alina_generate import Generator, digest, write_json
from evaluate import BASELINES, oracle
import pools

ROOT = Path(__file__).resolve().parent
CANDIDATE_COUNT = 50
TOP_K = 10
SEED = 42
CUTOFF = '2021-06-01'
HORIZON_DAYS = 30


def load_course(starter_dir):
    sys.path.insert(0, str(starter_dir))
    sys.path.insert(0, str(starter_dir.parent / 'far-trans-llm'))
    sys.path.insert(0, str(ROOT.parent / 'session2-ranker'))
    import bpr
    import encoder
    import prepare_rerank_inputs
    import ranker
    import run_zero_shot
    import starter
    return starter, encoder, ranker, bpr, prepare_rerank_inputs, run_zero_shot


def make_pool_inputs(users, candidates, contexts, factors, history, protocol, session2):
    user_factors, asset_factors, user_indices, item_indices = factors
    rows = {}
    for user in users:
        pool = candidates[user]
        values = asset_factors[[item_indices[asset] for asset in pool]] @ user_factors[user_indices[user]]
        order = sorted(zip(map(float, values), pool), key=lambda pair: (-pair[0], pair[1]))
        context = dict(contexts[user], candidate_assets=[{'id': asset} for asset in pool])
        rows[user] = session2.score_context(
            context, factors, set(history[user]), {'ranked_ids': [asset for _, asset in order[:TOP_K]]},
            protocol)
    return rows


def prepare(args, starter, bpr):
    assets, profiles, history, truth, end, excluded = starter.load_data(
        args.data_dir, CUTOFF, HORIZON_DAYS)
    users = starter.select_users(profiles, history, 'warm', args.max_users, None)
    if len(users) != args.max_users:
        raise ValueError(f'Expected exactly {args.max_users} warm users')
    features = {asset: starter.tokens(row) for asset, row in assets.items()}
    pop = starter.popularity_scores(history, assets)
    events = starter.scan_recent_events(args.data_dir, CUTOFF, assets)
    contexts, baselines = starter.contexts_for(
        users, assets, profiles, history, features, pop, CUTOFF, CANDIDATE_COUNT, False)
    recent = starter.recency_rankings(contexts, pop, events, k=TOP_K)
    recent_pools = starter.recency_rankings(contexts, pop, events, k=CANDIDATE_COUNT)
    pop_order = starter.order(pop)
    candidates = {name: {} for name in (*BASELINES, 'own_freq_then_pop')}
    for user in users:
        baselines[user].update(recent[user])
        cbf = [item['id'] for item in contexts[user]['candidate_assets']]
        candidates['cbf'][user] = cbf
        candidates['popularity'][user] = pop_order[:CANDIDATE_COUNT]
        for name, pool in recent_pools[user].items():
            candidates[name][user] = pool
        recent_buys = [(when, asset) for when, asset, kind in events[user] if kind == 'Buy']
        candidates['own_freq_then_pop'][user] = pools.build(
            history[user], assets, cbf, pop_order, recent_buys, CANDIDATE_COUNT
        )['own_freq_then_pop']
        for name in BASELINES:
            if candidates[name][user][:TOP_K] != baselines[user][name]:
                raise ValueError(f'Top-ten pool prefix differs from the course {name} baseline')
    eligible = set(assets)
    raw = bpr.read_pre_cutoff_buys(args.data_dir, date.fromisoformat(CUTOFF))
    pairs = {user: seen & eligible for user, seen in raw.items() if seen & eligible}
    train_start = time.perf_counter()
    factors = bpr.train_bpr(pairs, sorted(assets), factors=32, epochs=10,
                            lr=0.05, reg=0.01, seed=SEED)
    training_seconds = time.perf_counter() - train_start
    protocol = dict(teaching_defaults_not_official_grading_protocol=True, cutoff=CUTOFF,
                    end_exclusive=end, users=users, cohort_selection='warm',
                    eligible_assets=sorted(assets), exclude_seen=False, k=TOP_K,
                    candidate_count=CANDIDATE_COUNT, initial_positions='excluded',
                    empty_truth_policy='zero in primary mean; nonempty mean also reported',
                    duplicate_policy='exact full rows only', profile_use='display only in classical baselines',
                    asset_feature_fields=['assetCategory', 'assetSubCategory', 'sector', 'industry', 'marketID'])
    hashes = {}
    for name in ('transactions.csv', 'asset_information.csv', 'customer_information.csv', 'close_prices.csv'):
        with (args.data_dir / name).open('rb') as stream:
            hashes[name] = file_digest(stream, 'sha256').hexdigest()
    protocol['source_sha256'] = hashes
    protocol['protocol_hash'] = digest(protocol)
    return (users, assets, history, truth, events, contexts, pop, candidates,
            factors, protocol, excluded, training_seconds)


def encoder_pools(encoder, generator, starter, assets, users, history, pop):
    documents = {asset: encoder.source_text(row) for asset, row in sorted(assets.items())}
    results = generator.generate_all(
        [encoder.paraphrase_prompt(text) for text in documents.values()], 'encoder', 160)
    generated = {}
    failures = Counter()
    for (asset, source), result in zip(documents.items(), results, strict=True):
        text = result['text'].strip()
        if result['error'] or not 1 <= len(text.split()) <= 40:
            failures[result['error'] or ('empty' if not text else 'over_40_words')] += 1
            text = source
        generated[asset] = text
    original = encoder.tfidf(documents)
    combined = encoder.combine_views(original, encoder.tfidf(generated))
    candidates = {}
    for name, vectors in [('original_text_cbf', original), ('llm_encoder', combined)]:
        candidates[name] = {}
        for user in users:
            scores = encoder.history_scores(history[user], vectors)
            if not any(scores.values()):
                scores = pop
            candidates[name][user] = starter.order(scores)[:CANDIDATE_COUNT]
    return candidates, dict(assets=len(assets), invalid=dict(failures),
                            paraphrases_changed=sum(documents[i] != text for i, text in generated.items()))


def run_reranker(generator, zero_shot, users, inputs):
    responses = generator.generate_all(
        [zero_shot.prompt_for(inputs[user]['candidates']) for user in users],
        'session2_ranker', zero_shot.MAX_NEW_TOKENS)
    rankings, accepted, failures = {}, set(), Counter()
    for user, response in zip(users, responses, strict=True):
        try:
            if response['error']:
                raise ValueError(response['error'])
            rankings[user] = zero_shot.parse_ranking(response['text'], inputs[user]['candidates'])
            accepted.add(user)
        except ValueError as error:
            failures[str(error)] += 1
            rankings[user] = inputs[user]['bpr_top10']
    return rankings, accepted, dict(failures)


def run_provided(generator, ranker, users, assets, contexts, history, events, candidates, batch_size):
    import mlx.core as mx
    from evaluate import repair_and_complete

    # The course prompts are much longer than the Session 2 alias prompts.
    mx.clear_cache()
    mx.set_cache_limit(1_000_000_000)
    prompts = [ranker.build_prompt(contexts[user], assets, history[user], events[user])
               for user in users]
    while True:
        try:
            responses = generator.generate_all(prompts, 'provided_ranker', 512,
                                               batch_size=batch_size)
            break
        except RuntimeError as error:
            if batch_size == 1 or 'OutOfMemory' not in str(error):
                raise
        batch_size = max(1, batch_size // 2)
        mx.clear_cache()
        print(f'Course ranker hit Metal memory limit; resuming in batches of {batch_size}', flush=True)
    strict, repaired, accepted, failures = {}, {}, set(), Counter()
    for user, response in zip(users, responses, strict=True):
        pool = candidates[user]
        try:
            if response['error']:
                raise ValueError(response['error'])
            strict[user], _ = ranker.parse_ranking(response['text'], set(pool))
            accepted.add(user)
        except ValueError as error:
            failures[str(error)] += 1
            strict[user] = pool[:TOP_K]
        repaired[user] = repair_and_complete(response['text'], pool)
    return strict, repaired, accepted, dict(failures), batch_size


def score(starter, rankings, labels, users):
    return starter.aggregate([
        dict(ndcg_at_10=starter.ndcg10(rankings[user], labels[user]), relevant_count=len(labels[user]))
        for user in users
    ])


def score_pool(starter, users, labels, candidates, rankings, accepted, failures):
    for user, pool in candidates.items():
        if len(pool) != CANDIDATE_COUNT or len(set(pool)) != CANDIDATE_COUNT:
            raise ValueError('Invalid candidate pool')
        for method in rankings.values():
            starter.validate_ranking(method[user], pool)
    relevant = sum(len(labels[user]) for user in users)
    reachable = sum(len(labels[user].intersection(candidates[user])) for user in users)
    methods = {name: score(starter, ranks, labels, users) for name, ranks in rankings.items()}
    ceiling = methods['oracle']['ndcg_at_10']
    if any(row['ndcg_at_10'] > ceiling + 1e-12 for row in methods.values()):
        raise ValueError('Measured ranking exceeds its own oracle ceiling')
    cohort = [user for user in users if user in accepted]
    return {'metrics': methods,
            'coverage': {'relevant_pairs': relevant, 'reachable_pairs': reachable,
                         'labelled_users_with_no_reachable_pair': sum(
                             bool(labels[user]) and not labels[user].intersection(candidates[user])
                             for user in users)},
            'valid_llm_outputs': len(cohort), 'fallback_reasons': failures,
            'valid_output_cohort': {name: score(starter, ranks, labels, cohort)
                                    for name, ranks in rankings.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--starter-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--max-users', type=int, default=100)
    parser.add_argument('--cache-root', type=Path, help='Share exact-prompt cache across cohorts')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--provided-batch-size', type=int, default=4)
    args = parser.parse_args()
    if os.environ.get('PYTHONHASHSEED') != '42':
        parser.error('Set PYTHONHASHSEED=42 so the course CBF tie ordering is reproducible')
    if args.max_users < 1:
        parser.error('max-users must be positive')
    if min(args.batch_size, args.provided_batch_size) < 1:
        parser.error('Batch sizes must be positive')
    started = time.perf_counter()
    starter, encoder, ranker, bpr, session2, zero_shot = load_course(args.starter_dir.resolve())
    (users, assets, history, truth, events, contexts, pop, candidates, factors, protocol,
     excluded, training_seconds) = prepare(args, starter, bpr)
    if args.model_path.name != zero_shot.MODEL_REVISION:
        raise ValueError('Use the pinned Qwen snapshot directory named with its revision')
    settings = {'python': platform.python_version(), 'architecture': platform.machine(),
                'platform': platform.platform(), 'model': zero_shot.MODEL_ID,
                'revision': zero_shot.MODEL_REVISION, 'mlx': version('mlx'), 'mlx_lm': version('mlx-lm'),
                'transformers': version('transformers'), 'numpy': version('numpy'),
                'device': 'Apple Metal', 'batch_size': args.batch_size,
                'dtype': 'bfloat16',
                'do_sample': False, 'thinking': False, 'seed': SEED,
                'python_hash_seed': '42',
                'generator_source_sha256': digest((ROOT / 'alina_generate.py').read_text()),
                'max_new_tokens': {'encoder': 160, 'session2_ranker': 128, 'provided_ranker': 512}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_root = args.cache_root or args.output_dir / 'generation_cache'
    generation = Generator(args.model_path, cache_root / digest(settings), args.batch_size)
    labels = {user: set(truth.get(user, ())) & assets.keys() for user in users}
    sparse = [user for user in users if 1 <= sum(history[user].values()) <= 3]
    metrics = {'complete': False, 'settings': settings, 'protocol_hash': protocol['protocol_hash'],
               'cutoff': CUTOFF, 'end_exclusive': protocol['end_exclusive'],
               'eligible_assets': len(assets), 'candidate_count': CANDIDATE_COUNT,
               'data_sha256': protocol['source_sha256'], 'excluded_rows': excluded, 'users': len(users),
               'users_with_truth': sum(bool(row) for row in labels.values()),
               'sparse_users': len(sparse), 'sparse_users_with_truth': sum(bool(labels[u]) for u in sparse),
               'preparation_seconds': time.perf_counter() - started - training_seconds,
               'bpr_training_seconds': training_seconds, 'pools': {}}
    predictions, valid_by_pool = {}, {}
    common_valid = set(users)
    metrics_path = args.output_dir / 'metrics.json'
    write_json(metrics_path, metrics)
    for pool_name in (*BASELINES, 'own_freq_then_pop', 'original_text_cbf', 'llm_encoder'):
        if pool_name == 'original_text_cbf':
            extra, metrics['encoder'] = encoder_pools(
                encoder, generation, starter, assets, users, history, pop)
            candidates.update(extra)
        pool = candidates[pool_name]
        inputs = make_pool_inputs(users, pool, contexts, factors, history, protocol, session2)
        llm, accepted, failures = run_reranker(generation, zero_shot, users, inputs)
        rankings = {'initial': {user: pool[user][:TOP_K] for user in users},
                    'bpr_mf': {user: inputs[user]['bpr_top10'] for user in users},
                    'repeat_first': {user: inputs[user]['repeat_first_top10'] for user in users},
                    'session2_llm': llm,
                    'oracle': {user: oracle(starter, pool[user], labels[user]) for user in users}}
        if pool_name in BASELINES:
            common_valid.intersection_update(accepted)
        result = score_pool(starter, users, labels, pool, rankings, accepted, failures)
        result['candidate_order_sha256'] = digest([pool[user] for user in users])
        result['sparse_cohort'] = {name: score(starter, ranks, labels, sparse)
                                   for name, ranks in rankings.items()}
        metrics['pools'][pool_name] = result
        predictions[pool_name] = rankings
        valid_by_pool[pool_name] = accepted
        write_json(metrics_path, metrics)
        print(f'Completed {pool_name}: {len(accepted)}/{len(users)} valid ranks', flush=True)
    metrics['common_valid_output_users'] = len(common_valid)
    metrics['common_valid_output_cohort'] = {
        pool_name: {method: score(starter, ranks, labels, [u for u in users if u in common_valid])
                    for method, ranks in predictions[pool_name].items()}
        for pool_name in BASELINES}
    write_json(metrics_path, metrics)
    strict, repaired, accepted, failures, provided_batch_size = run_provided(
        generation, ranker, users, assets, contexts, history, events, candidates['cbf'],
        args.provided_batch_size)
    provided = {'provided_llm': strict, 'repair_and_complete': repaired}
    provided_control = {'initial': predictions['cbf']['initial'], 'oracle': predictions['cbf']['oracle']}
    metrics['provided_ranker'] = score_pool(
        starter, users, labels, candidates['cbf'], provided | provided_control,
        accepted, failures)
    metrics['provided_ranker']['batch_size'] = provided_batch_size
    predictions['cbf'].update(provided)
    valid_by_pool['provided_cbf'] = accepted
    with (args.output_dir / 'ranker_acceptance.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['pool', 'user', 'accepted'])
        for pool, accepted_users in valid_by_pool.items():
            writer.writerows((pool, user, int(user in accepted_users)) for user in users)
    write_json(args.output_dir / 'protocol.json', protocol)
    with (args.output_dir / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['pool', 'method', 'user', 'rank', 'asset', 'relevant'])
        for name, methods in predictions.items():
            for method, by_user in methods.items():
                for user, ranks in by_user.items():
                    writer.writerows((name, method, user, position, asset, int(asset in labels[user]))
                                     for position, asset in enumerate(ranks, 1))
    labelled_sparse = [user for user in sparse if labels[user]]
    if labelled_sparse:
        user = labelled_sparse[0]
        methods = predictions['cbf']
        hit_ranks = {name: [i for i, asset in enumerate(ranks[user], 1) if asset in labels[user]]
                     for name, ranks in methods.items()}
        ideal = sum(1 / math.log2(i + 1) for i in range(1, min(TOP_K, len(labels[user])) + 1))
        metrics['worked_example'] = {
            'cohort': f'first labelled sparse user in the fixed D{len(users)} order', 'pool': 'cbf',
            'relevant_count': len(labels[user]), 'hit_ranks': hit_ranks,
            'ideal_dcg': ideal,
            'verified_ndcg_at_10': {
                name: sum(1 / math.log2(i + 1) for i in hits) / ideal
                for name, hits in hit_ranks.items()}}
    metrics.update(complete=True, generation_seconds=generation.generation_seconds,
                   cache_hits=generation.cached, model_load_seconds=generation.backend_load_seconds,
                   wall_seconds=time.perf_counter() - started)
    write_json(metrics_path, metrics)
    print(f'Completed D{len(users)} benchmark in {metrics["wall_seconds"]:.1f} s', flush=True)


if __name__ == '__main__':
    main()

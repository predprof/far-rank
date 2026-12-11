"""Recompute FAR-Trans cohort metrics from saved ranks and raw June Buy labels."""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

output, data = map(Path, sys.argv[1:])
metrics = json.loads((output / 'metrics.json').read_text())
assert metrics['complete']
protocol = json.loads((output / 'protocol.json').read_text())
assert metrics['protocol_hash'] == protocol['protocol_hash']
assert protocol == json.loads((output / 'baseline/protocol.json').read_text())
eligible, users = set(protocol['eligible_assets']), protocol['users']
labels = {user: set() for user in users}
past_buys = defaultdict(set)
with (data / 'transactions.csv').open(newline='', encoding='utf-8') as stream:
    for row in csv.DictReader(stream):
        user = row['customerID']
        asset = row['ISIN']
        if (user not in labels or asset not in eligible or row['transactionType'] != 'Buy'
                or int(row['transactionID']) < 0):
            continue
        timestamp = row['timestamp'][:10]
        if timestamp < protocol['cutoff']:
            past_buys[user].add(tuple(row.values()))
        elif timestamp < protocol['end_exclusive']:
            labels[user].add(asset)
assert sum(map(bool, labels.values())) == metrics['users_with_truth']
sparse = [user for user in users if 1 <= len(past_buys[user]) <= 3]
assert len(sparse) == metrics['sparse_users']
assert sum(bool(labels[user]) for user in sparse) == metrics['sparse_users_with_truth']
weights = [1 / math.log2(rank + 1) for rank in range(1, 11)]
rankings = defaultdict(lambda: defaultdict(dict))
values = defaultdict(dict)
with (output / 'predictions.csv').open(newline='') as stream:
    for row in csv.DictReader(stream):
        user, method, pool = row['user'], row['method'], row['pool']
        rank, asset = int(row['rank']), row['asset']
        assert asset in eligible and int(row['relevant']) == int(asset in labels[user])
        assert rank not in rankings[pool, method][user]
        rankings[pool, method][user][rank] = asset
for method, by_user in rankings.items():
    assert set(by_user) == set(users)
    for user, ordered in by_user.items():
        assert set(ordered) == set(range(1, 11)) and len(set(ordered.values())) == 10
        relevant = labels[user]
        dcg = math.fsum(weights[rank - 1] for rank, asset in ordered.items() if asset in relevant)
        values[method][user] = dcg / math.fsum(weights[:len(relevant)]) if relevant else 0.0

def verify(method, cohort, expected):
    nonempty = [user for user in cohort if labels[user]]
    assert expected['users'] == len(cohort)
    assert expected['nonempty_truth_users'] == len(nonempty)
    for key, subset in [('ndcg_at_10', cohort), ('ndcg_at_10_nonempty', nonempty)]:
        if subset:
            mean = math.fsum(values[method][user] for user in subset) / len(subset)
            assert math.isclose(mean, expected[key], abs_tol=1e-12, rel_tol=0)
        else:
            assert expected[key] is None

accepted = defaultdict(set)
with (output / 'ranker_acceptance.csv').open(newline='') as stream:
    for row in csv.DictReader(stream):
        if int(row['accepted']):
            accepted[row['pool']].add(row['user'])
verified = 0
for pool_name, result in metrics['pools'].items():
    assert len(accepted[pool_name]) == result['valid_llm_outputs']
    assert len(accepted[pool_name]) + sum(result['fallback_reasons'].values()) == len(users)
    for method, row in result['metrics'].items():
        verify((pool_name, method), users, row)
        verify((pool_name, method), [user for user in users if user in accepted[pool_name]],
               result['valid_output_cohort'][method])
        verify((pool_name, method), sparse, result['sparse_cohort'][method])
        verified += 1
    assert all(rankings[pool_name, 'session2_llm'][user] == rankings[pool_name, 'bpr_mf'][user]
               for user in users if user not in accepted[pool_name])
    assert sum(map(len, labels.values())) == result['coverage']['relevant_pairs']
    if max(map(len, labels.values())) <= 10:
        reachable = sum(sum(asset in labels[user] for asset in ranks.values())
                        for user, ranks in rankings[pool_name, 'oracle'].items())
        assert reachable == result['coverage']['reachable_pairs']
with (output / 'baseline/predictions.csv').open(newline='') as stream:
    for row in csv.DictReader(stream):
        order = rankings[row['method'], 'initial']
        assert order[row['user_id']][int(row['rank'])] == row['ISIN']
provided = metrics['provided_ranker']
assert len(accepted['provided_cbf']) == provided['valid_llm_outputs']
for method, row in provided['metrics'].items():
    verify(('cbf', method), users, row)
    verify(('cbf', method), [user for user in users if user in accepted['provided_cbf']],
           provided['valid_output_cohort'][method])
    verified += 1
common = set.intersection(*(accepted[name] for name in metrics['common_valid_output_cohort']))
assert len(common) == metrics['common_valid_output_users']
for pool_name, methods in metrics['common_valid_output_cohort'].items():
    for method, row in methods.items():
        verify((pool_name, method), [user for user in users if user in common], row)
example = metrics.get('worked_example')
if example:
    for method, hit_ranks in example['hit_ranks'].items():
        computed = math.fsum(weights[rank - 1] for rank in hit_ranks) / example['ideal_dcg']
        assert math.isclose(computed, example['verified_ndcg_at_10'][method], abs_tol=1e-12)
print(f'Recomputed both nDCG means for {verified} rows from raw June labels and saved ranks.')
print('Verified accepted-response cohorts, every Session 2 fallback, and retrieval coverage.')

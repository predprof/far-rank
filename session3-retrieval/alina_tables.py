"""Write FAR-Trans metric tables from saved benchmark results."""

import argparse
import hashlib
import json
from pathlib import Path

POOLS = {
    'popularity': 'Popularity',
    'cbf': 'Course CBF',
    'latest_buy': 'Latest buy',
    'latest_buy_or_sell': 'Latest buy or sell',
    'own_freq_then_pop': 'Own frequency → popularity',
    'original_text_cbf': 'Original-text TF-IDF',
    'llm_encoder': 'Qwen-augmented TF-IDF',
}
RANKERS = ('initial', 'bpr_mf', 'repeat_first', 'session2_llm', 'oracle')


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def pair(row):
    if row is None:
        return 'Pending'
    return ' / '.join(
        f'{row[key]:.4f}' if row[key] is not None else '—'
        for key in ('ndcg_at_10', 'ndcg_at_10_nonempty'))


def table(columns, rows):
    header = '| ' + ' | '.join(columns) + ' |'
    separator = '| ' + ' | '.join(['---'] + ['---:'] * (len(columns) - 1)) + ' |'
    return '\n'.join([header, separator, *['| ' + ' | '.join(row) + ' |' for row in rows]])


def cohort_section(run, size):
    partial = read_json(run / 'metrics.json')
    controls = read_json(run / 'controls.json')
    manifest = partial or controls
    if not manifest:
        return [f'## D{size}', 'Run preparation is in progress.']
    if partial and controls and partial['protocol_hash'] != controls['protocol_hash']:
        raise ValueError('Control and model protocol hashes differ')
    complete = partial.get('complete', False)
    pools = {**controls.get('pools', {}), **partial.get('pools', {})}
    rows = []
    for name, label in POOLS.items():
        pool = pools.get(name)
        if not pool:
            continue
        coverage = pool['coverage']
        rows.append([
            label, *(pair(pool['metrics'].get(method)) for method in RANKERS),
            f"{coverage['reachable_pairs']}/{coverage['relevant_pairs']}",
            str(pool['valid_llm_outputs']) if 'valid_llm_outputs' in pool else 'Pending',
        ])
    marker = run / 'verification.sha256'
    verified = (complete and marker.is_file() and
                marker.read_text().strip() == hashlib.sha256((run / 'metrics.json').read_bytes()).hexdigest())
    status = 'Verified' if verified else (
        'Complete, verification pending' if complete else 'Model inference in progress')
    lines = [
        f'## D{size}',
        f"{status}. {manifest['users']} warm users, {manifest['users_with_truth']} with June "
        f"purchases. The sparse cohort has {manifest['sparse_users']} users with one to "
        f"three historical Buy events, including {manifest['sparse_users_with_truth']} "
        f"with June purchases. Protocol hash `{manifest['protocol_hash']}`.",
        '### Course baselines, retrieval ablation, and Session 2 reranking',
        table(['Candidate pool', 'Initial', 'BPR-MF', 'Repeat-first', 'Session 2 Qwen', 'Oracle',
               'Reachable pairs', 'Valid Qwen ranks'], rows),
    ]
    provided = partial.get('provided_ranker')
    if provided:
        lines += ['### Course-provided reranker on CBF',
                  table(['Method', 'Mean nDCG@10'], [
                      ['Course strict policy', pair(provided['metrics']['provided_llm'])],
                      ['Arman’s repair-and-complete policy', pair(provided['metrics']['repair_and_complete'])],
                  ]),
                  f"{provided['valid_llm_outputs']} users produced a ranking accepted by the course parser."]
    else:
        lines += ['### Course-provided reranker on CBF', 'Pending inference.']
    common = partial.get('common_valid_output_cohort')
    if common:
        counts = common['cbf']['initial']
        lines += ['### Shared cohort with valid Qwen predictions',
                  f"{counts['users']} users produced a valid ranking before fallback in all four "
                  f"course pools. {counts['nonempty_truth_users']} had June purchases.",
                  table(['Candidate pool', 'Initial', 'BPR-MF', 'Session 2 Qwen'], [
                      [POOLS[name], *(pair(group[method]) for method in ('initial','bpr_mf','session2_llm'))]
                      for name, group in common.items()
                  ])]
    elif not complete:
        lines += ['### Shared cohort with valid Qwen predictions', 'Pending inference.']
    if status == 'Verified':
        settings = partial['settings']
        lines.append(f"Inference used Qwen3-1.7B revision `{settings['revision']}` with unquantized "
                     f"bfloat16 weights, greedy decoding and thinking disabled. MLX {settings['mlx']} "
                     f"and MLX-LM {settings['mlx_lm']} used batch sizes {settings['batch_size']} for "
                     f"Session 2 and {provided['batch_size']} for the course ranker.")
        lines.append(f"[Aggregate JSON](alina_d{size}.json). The independent verifier recomputed "
                     'the metrics from saved ranks and raw June transactions.')
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cohorts', nargs='+', type=int, choices=(300, 1000), default=(300, 1000))
    args = parser.parse_args()
    cohort_title = ' and '.join(f'D{size}' for size in args.cohorts)
    parts = [
        f'# FAR-Trans Session 3 development results on {cohort_title}',
        'Each cohort is a prefix of Arman’s seed-42 SHA-256 warm-user ordering. '
        'The cutoff is 1 June 2021. Labels are eligible Buy events through 30 June. '
        'Repeat purchases are eligible, and each reranker receives a fixed pool of 50 assets.',
        'Metric cells show mean nDCG@10 across the full reporting cohort / users in that '
        'cohort with an eligible June purchase. Empty truth contributes zero to the first mean.',
    ]
    for size in args.cohorts:
        parts += cohort_section(args.runs / f'd{size}', size)
    parts += [
        '## Reproduce',
        'Run the starter and `alina_d100.py` with the same `--max-users` value. '
        'Set `--cache-root` to the shared generation cache to reuse exact responses for '
        'overlapping users. The D100 notes list the model, environment and verification commands. '
        '[D100 reproduction instructions](ALINA_D100.md#reproduce)',
    ]
    temporary = args.out.with_suffix(args.out.suffix + '.tmp')
    temporary.write_text('\n\n'.join(parts) + '\n')
    temporary.replace(args.out)


if __name__ == '__main__':
    main()

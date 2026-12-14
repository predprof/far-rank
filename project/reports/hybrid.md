# Recency and Qwen rank fusion on FAR-Trans

**Equal weights on Recency and Qwen Strict gave the highest development mean.**
The selected hybrid used the history-first pool (`own_freq_then_pop`). On the
official 433 buyers it scored **0.507261 nDCG@10**, compared with **0.505654**
for Recency alone. The paired difference of **+0.001608** has a 95% interval
of **[−0.009530, +0.012941]**. The data are compatible with a small gain or
loss from adding Qwen to Recency.

This is an exploratory follow-up. The idea arose after the team had seen the
official [two-pool comparison](paired-433.md) and the [Recency control](../algorithms/prompt_recency.py).
The team used June development scores to select the hybrid configuration.
Only that configuration was evaluated on the September–October benchmark.
The original comparison of Qwen gains across pools remains the primary study.

## How the ranking works

Both components see the same ordered shortlist of 50 assets. **Recency** lists
recent purchases first, then other assets by visible purchase count, then the
original candidates, skipping duplicates. **Qwen3-1.7B** provides the other
top ten. Strict falls back to the original top ten when parsing fails. Repair
keeps valid distinct candidate codes and fills gaps from the original order.

We combined the two top tens with weighted Borda scores. Each list gives ten
points to its first asset, nine to its second and one to its tenth. Assets
absent from a list receive zero points from that list. With Recency weight
*w*, the final score is *w × Recency points + (1 − w) × Qwen points*.
We take the ten highest scores and break ties in the original candidate order.
For example, ranks 2 and 4 yield eight points at equal weights. The first
weight in each pair always belongs to Recency.

## Development selection

D300 includes 300 users with purchase history before 1 June 2021. Of these,
38 bought an eligible asset in June. The other 262 contribute zero to the
mean. We selected the highest **unrounded** mean nDCG@10 among 16 configurations
and checked it against the available non-oracle controls. There was no tie for first.

| Recency / Qwen | Popularity · Strict | Popularity · Repair | History · Strict | History · Repair |
|---|---:|---:|---:|---:|
| 100 / 0 | 0.041656 | 0.041656 | 0.051107 | 0.051107 |
| 90 / 10 | 0.041732 | 0.041758 | 0.051050 | 0.051050 |
| 70 / 30 | 0.040956 | 0.041755 | 0.051023 | 0.051023 |
| 50 / 50 | 0.038531 | 0.039731 | **0.052519** | 0.052288 |
| 30 / 70 | 0.038849 | 0.040479 | 0.052078 | 0.051701 |
| 0 / 100 | 0.035831 | 0.038314 | 0.051337 | 0.050670 |

The endpoint rows show the individual components. Latest Buy or Sell was the
strongest classical method on D300 at 0.051991. The hybrid exceeded it by
0.000528 with a paired 95% interval of [−0.007323, +0.008294]. The small
number of active buyers and selection across 16 settings limit what this
difference can establish. The best development mean supports a choice for
evaluation, but does not establish a reliable improvement.

Both pools had three generation failures. All users were retained. Strict
fallbacks, including those failures, numbered 54 for popularity and 75 for
history first. Every raw response was processed under both policies. The
resulting 1,200 rankings matched the archived predictions. We checked the
order of all 600 candidate lists and reproduced the development scores.

[Full grid in CSV](../results/development/hybrid-d300/grid.csv) ·
[Development metrics, contrasts and hashes](../results/development/hybrid-d300/metrics.json)

## Official evaluation

The single method `own_freq_then_pop/hybrid_strict_r50_q50` uses input data
from before 1 September 2021. The target window runs from 1 September through
30 October inclusive. All 433 buyers receive ten distinct eligible assets.
The instructor's unmodified FKN v2 evaluator accepted all 4,330 rows.

| Method | Mean nDCG@10 | Hybrid minus method | Paired 95% interval |
|---|---:|---:|---:|
| Selected hybrid | **0.507261** | — | — |
| Recency | 0.505654 | +0.001608 | [−0.009530, +0.012941] |
| Qwen Strict | 0.451059 | +0.056202 | [+0.045380, +0.067014] |
| Initial history-first order | 0.462952 | +0.044309 | [+0.030343, +0.058229] |
| BPR-MF | 0.296913 | +0.210349 | [+0.185347, +0.234761] |
| Latest Buy or Sell | 0.487530 | +0.019731 | [+0.005680, +0.033658] |

Latest Buy or Sell ranks across the eligible universe. The other methods share
the same history-first pool. Differences use full precision before rounding.
Against Recency, the hybrid improved nDCG@10 for 170 buyers, tied for 82 and
lowered it for 181. The small positive mean reflects the size of the changes.

The hybrid improves on Qwen Strict alone. The comparison with Recency alone
is the relevant test for the incremental benefit of Qwen. Given the uncertainty
and the additional cost of generating model outputs, this result provides
limited evidence for deploying Qwen alongside Recency. No new model calls
were needed for this analysis. A deployment would still incur inference cost.

Intervals use 10,000 paired user bootstrap draws, seed 42, with the 2.5th
and 97.5th percentiles. They are pointwise and conditional on the saved
runs. They do not account for model selection, time-window variation or the
earlier inspection of official results. The benchmark includes active buyers
selected using future activity. The two cohorts differ in window and selection.

[Official metrics and CSV checksum](../results/final/hybrid-433/metrics.json)

## Reproduction

The inputs are the [Session 3 archive at 8a2ceb8](https://github.com/predprof/far-rank/commit/8a2ceb8873bf9712a579f71f2b7c335713350630)
and the [paired comparison at d8d3b73](https://github.com/predprof/far-rank/commit/d8d3b73d79bb6e0635516096e7e820134776a9bf).
The new [fusion rule](../algorithms/rank_fusion.py), [runner](../evaluation/hybrid.py)
and [Recency rule](../algorithms/prompt_recency.py) are identified by their
SHA-256 hashes in the metrics files. The analysis used Python 3.13.7 and
NumPy 2.4.6. Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
used greedy decoding with thinking off, CPU FP32 for D300 and MPS FP32 for
the official run. D300 used full history counts. The official run shortened
history when required by the 8,192-token budget. On the history-first pool,
79 official histories were shortened and Strict fell back for 55 users.

Run from the repository root. Keep the eight Session 3 files under
`project/results/local/d300-session3/`. These are `results.json` and
`results_predictions.csv` plus `pools.json`, `responses.jsonl` and
`generation_meta.json` inside both `pop/` and `own_freq_then_pop/`.
The D300 archive is needed only to repeat the search. To reproduce the official
result with the committed selection, start with the [controls](../README.md#reproduce-the-controls)
and the [Qwen generation command](paired-433.md#regenerate-the-two-inputs-if-needed)
for `own_freq_then_pop` only. Keep the four files from that run in
`project/results/local/own-freq-then-pop-433/`. The runner checks each prompt
against its pre-cutoff reconstruction before using it for Recency. No model is
loaded when scoring existing generations. A fresh generation may differ from
the recorded run, so compare the prediction hashes when replicating.

```bash
python3 -B -m unittest project.tests.test_hybrid
# Optional when using the published development selection.
PYTHONHASHSEED=42 python3 -B -m project.evaluation.hybrid development \
  --package-dir ../FAR_Trans_GSB_FKN_Final_433_v2 --data-dir ../FAR-Trans
PYTHONHASHSEED=42 python3 -B -m project.evaluation.hybrid official \
  --package-dir ../FAR_Trans_GSB_FKN_Final_433_v2 --data-dir ../FAR-Trans \
  --run-dir project/results/local/controls-433
```

The second stage verifies the development choice and component hashes before
writing `project/results/local/hybrid-433/predictions.csv`. The unmodified
evaluator writes its result through the runner to the adjacent `predictions.json`.
Both files and the D300 per-user rankings stay in ignored local directories.

## Review follow-up: non-LLM controls and a repair validity audit

[`project/evaluation/review_followup.py`](../evaluation/review_followup.py)
answers three questions raised by review of an earlier draft, from the same
validated inputs as above:

- Does the P-versus-H asymmetry already appear without any language model?
  Recency alone gains 0.2604 over the initial order on P but only 0.0427 on H
  (difference 0.2177, 95% CI [0.1932, 0.2421]) -- comparable to Qwen's own
  0.1505, so part of the primary contrast is not LLM-specific.
- What does a no-Qwen fusion control score? Fusing Recency with the pool's
  own unranked order at the selected hybrid's weight scores 0.512733,
  *above* both Recency alone (0.505654) and the real hybrid (0.507261); the
  hybrid's gain over this control is -0.0055 (95% CI [-0.0138, 0.0027]).
- How much of Repair's gain over Strict is fallback recovery versus revision
  of an already-valid response? On P, Repair leaves all 237 valid Strict
  responses unchanged. On H, it changes exactly 2 of 378 (one improved or
  tied, one degraded).

Run with the same `--pop`/`--own` arguments as `paired_comparison.py`:

```bash
PYTHONHASHSEED=42 python3 -B -m project.evaluation.review_followup \
  --package-dir ../FAR_Trans_GSB_FKN_Final_433_v2 --data-dir ../FAR-Trans \
  --run-dir project/results/local/controls-433
```

Full results: [`project/results/final/review-followup-433/metrics.md`](../results/final/review-followup-433/metrics.md).

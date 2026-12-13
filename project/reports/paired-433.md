# Qwen adds more to a popularity list than to a purchase-history list

**The planned hypothesis is supported on the 433 official users.** The Qwen + repair gain over the initial top ten was +0.1390 on `pop` and −0.0115 on `own_freq_then_pop`. The paired difference in gains was **+0.1505 [+0.1301, +0.1707]** in nDCG@10 units. Its entire 95% confidence interval is above zero, meeting the decision rule in the experiment plan.

The largest absolute score among the eight conditions came from the initial purchase-history order (0.4630). Qwen + repair improved the popularity list to 0.3553. The history-first list retained a higher score after the same reranking policy (0.4514). A larger gain and a higher final score answer different questions.

![Paired changes relative to each pool's initial top ten](../results/final/paired-433/gains.svg)

## Official results

Each cell gives a mean followed by its 95% percentile bootstrap interval. Each method retains all 433 users. Higher nDCG@10 is better.

| Method | `pop` | `own_freq_then_pop` |
|---|---:|---:|
| Initial top ten | 0.2164 [0.1952, 0.2379] | 0.4630 [0.4369, 0.4893] |
| BPR-MF | 0.2942 [0.2706, 0.3184] | 0.2969 [0.2733, 0.3214] |
| Qwen + strict | 0.2980 [0.2738, 0.3226] | 0.4511 [0.4256, 0.4767] |
| Qwen + repair | 0.3553 [0.3310, 0.3789] | 0.4514 [0.4254, 0.4772] |

## Paired comparisons

Each entry is the first method minus the second for the same users in the same pool. Differences use full-precision values before rounding. Use these intervals to compare methods directly.

| Contrast | `pop` | `own_freq_then_pop` |
|---|---:|---:|
| repair − initial | +0.1390 [+0.1215, +0.1570] | −0.0115 [−0.0247, +0.0016] |
| strict − initial | +0.0817 [+0.0670, +0.0969] | −0.0119 [−0.0246, +0.0009] |
| BPR-MF − initial | +0.0779 [+0.0619, +0.0944] | −0.1660 [−0.1885, −0.1438] |
| repair − strict | +0.0573 [+0.0445, +0.0705] | +0.0004 [−0.0028, +0.0037] |
| repair − BPR-MF | +0.0611 [+0.0405, +0.0818] | +0.1545 [+0.1304, +0.1788] |
| strict − BPR-MF | +0.0038 [−0.0160, +0.0233] | +0.1541 [+0.1303, +0.1781] |

- **Popularity.** Strict and BPR-MF have similar point estimates. The interval for their difference crosses zero. Repair improves on both and has the largest score in this pool.
- **Purchase history first.** Both Qwen estimates are slightly below the initial ranking. Both intervals against the initial ranking contain zero, so the data leave small improvements and losses plausible. BPR-MF falls below the initial order.
- **Response handling.** The direction of the primary contrast persists with the strict policy. Its secondary difference in gains is +0.0936 [+0.0750, +0.1120]. The gain from repair over strict is concentrated in the popularity pool.

## Why the parser matters

Both Qwen policies use the same raw response for each user in a pool. Strict falls back to the original first ten when the supplied parser rejects an answer. Repair preserves distinct in-pool identifiers in generation order and fills any gaps from the initial order. On a strict fallback the per-user strict gain is exactly zero. A valid list after repair need not earn a higher score.

| Pool | Strict fallbacks | Top-ten lists changed by repair vs strict | Histories shortened |
|---|---:|---:|---:|
| `pop` | 196 (45.3%) | 196 | 79 |
| `own_freq_then_pop` | 55 (12.7%) | 53 | 79 |

## Design and limits

The primary user-level contrast is `(pop repair − pop initial) − (history repair − history initial)`. A simple check using the rounded gains gives `+0.1390 − (−0.0115) = +0.1505`. The calculation uses the saved full-precision scores. The comparison passes `pop` first and `own_freq_then_pop` second. Both the reference calculation and the independent bootstrap use this order.

- **Cohort.** FAR-Trans FKN v2, 433 buyer-selected users and 785 eligible assets. Inputs precede 1 September 2021. Evaluation covers 1 September through 30 October 2021 inclusive. Repeat purchases are eligible. No user is excluded after a fallback.
- **Controls.** Both pools contain 50 distinct candidates. `pop` uses distinct-buyer popularity. `own_freq_then_pop` starts with previously bought assets in descending purchase frequency, then fills from popularity. Within each pool all methods share identical candidates and initial order. The same fitted BPR model scores both pools.
- **Model.** Qwen/Qwen3-1.7B at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. Python 3.13.3, Torch 2.15.0, Transformers 4.57.6, MPS, FP32, greedy decoding, thinking disabled, 15 recent events and a 512-token generation allowance inside an 8,192-token budget. Both runs use the same history truncation rule. The 11 records saved before the `pop` run resumed report a cap of 40. Their histories were shorter, and all 11 logged prompts match the full-history prompts.
- **Uncertainty.** Resample 433 user indices with replacement, 10,000 times, NumPy seed 42. A draw keeps all eight results together. Intervals use the 2.5th and 97.5th percentiles. Only the repair difference in gains is primary. Secondary intervals are pointwise, without a multiplicity adjustment. They capture variation across users conditional on these runs and leave model, hardware and time-window variation unmeasured.
- **Scope.** Pool membership and starting order both change. The comparison cannot isolate which caused the difference, establish equivalence on the history pool or establish an advantage for every customer. The official results are for testing this claim. Method selection for submission belongs on development data.

## Verification and reproduction

[Aggregate metrics and input hashes](../results/final/paired-433/metrics.json) · [Evaluation script](../evaluation/paired_comparison.py) · [Tests](../tests/test_paired_comparison.py)

The analysis checks user IDs, prompt hashes, logged outputs and candidate order before scoring. Each of the eight CSVs contains 4,330 recommendations. The instructor's unmodified CLI validated each file. An independent binary nDCG@10 computation matched the eight means within 1e-12. Gains and the primary interval matched the comparison code at `953e24f20c7b17a878be0e71e5ecfde080859a5e`. The controls manifest records `8877af521f0a75032df741728a5ee3c26e41a152`. The generation runner comes from `3ee880e22387cbddacb20d2b9b5f3b4ec979c87c`. [The metrics file](../results/final/paired-433/metrics.json) records the source and artifact hashes.

### Score frozen runs

Run from the repository root with Python 3.13.3 and NumPy 2.4.2. Follow the [controls instructions](../README.md#reproduce-the-controls) to obtain the matching `manifest.json`, `pools.json` and `predictions.csv`. The two local generation directories are `project/results/local/pop-433` and `project/results/local/own-freq-then-pop-433`. Each requires `identity.json`, `generation_meta.json`, `generations.jsonl` and `responses.jsonl`. Pass `--pop` and `--own` to use alternate directories.

```bash
python3 -B -m unittest project.tests.test_paired_comparison project.tests.test_rerank
python3 -B -m project.evaluation.paired_comparison \
  --package-dir ../FAR_Trans_GSB_FKN_Final_433_v2 \
  --data-dir ../FAR-Trans \
  --run-dir project/results/local/controls-433
```

Per-user predictions and evaluator logs stay under the ignored `project/results/local/paired-433/` directory. The script writes aggregate metrics to `project/results/final/paired-433/metrics.json`. Use `--output` to write a separate replication file. This comparison does not select a submission method.

### Regenerate the two inputs if needed

The repository excludes the raw responses. To regenerate them, use the model revision and software versions above with the model cached locally. The runner uses the instructor's package and verifies the saved candidate file. Each command resumes from its own output directory. Use fresh directories for a new independent run.

```bash
for pool in pop own_freq_then_pop
do
  output_name=$(printf '%s' "$pool" | tr '_' '-')
  python3 -B -m project.evaluation.llm_official \
    --package-dir ../FAR_Trans_GSB_FKN_Final_433_v2 \
    --data-dir ../FAR-Trans \
    --run-dir project/results/local/controls-433 \
    --pool "$pool" --device mps \
    --model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
    --candidate-count 50 --history-events 15 --max-new-tokens 512 \
    --output-dir "project/results/local/$output_name-433"
done
```

# FAR-Trans Session 3 development results on D300

Each cohort is a prefix of Arman’s seed-42 SHA-256 warm-user ordering. The cutoff is 1 June 2021. Labels are eligible Buy events through 30 June. Repeat purchases are eligible, and each reranker receives a fixed pool of 50 assets.

Metric cells show mean nDCG@10 across the full reporting cohort / users in that cohort with an eligible June purchase. Empty truth contributes zero to the first mean.

## D300

Verified. 300 warm users, 38 with June purchases. The sparse cohort has 165 users with one to three historical Buy events, including 5 with June purchases. Protocol hash `2a04648d0380afd8ffd07799017e1bcc2465dbc6b3a1706eea88ade0df16189e`.

### Course baselines, retrieval ablation, and Session 2 reranking

| Candidate pool | Initial | BPR-MF | Repeat-first | Session 2 Qwen | Oracle | Reachable pairs | Valid Qwen ranks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity | 0.0276 / 0.2179 | 0.0323 / 0.2547 | 0.0361 / 0.2851 | 0.0258 / 0.2040 | 0.0998 / 0.7877 | 72/98 | 229 |
| Course CBF | 0.0351 / 0.2775 | 0.0369 / 0.2911 | 0.0388 / 0.3066 | 0.0282 / 0.2225 | 0.0563 / 0.4443 | 26/98 | 257 |
| Latest buy | 0.0498 / 0.3929 | 0.0356 / 0.2810 | 0.0423 / 0.3338 | 0.0342 / 0.2703 | 0.1126 / 0.8891 | 81/98 | 233 |
| Latest buy or sell | 0.0520 / 0.4105 | 0.0356 / 0.2810 | 0.0423 / 0.3338 | 0.0332 / 0.2622 | 0.1159 / 0.9154 | 82/98 | 233 |
| Own frequency → popularity | 0.0509 / 0.4016 | 0.0356 / 0.2810 | 0.0423 / 0.3338 | 0.0342 / 0.2703 | 0.1126 / 0.8891 | 81/98 | 233 |
| Original-text TF-IDF | 0.0443 / 0.3498 | 0.0394 / 0.3111 | 0.0446 / 0.3520 | 0.0295 / 0.2327 | 0.0903 / 0.7130 | 60/98 | 245 |
| Qwen-augmented TF-IDF | 0.0453 / 0.3578 | 0.0388 / 0.3061 | 0.0446 / 0.3523 | 0.0337 / 0.2662 | 0.0895 / 0.7065 | 59/98 | 249 |

### Course-provided reranker on CBF

| Method | Mean nDCG@10 |
| --- | ---: |
| Course strict policy | 0.0340 / 0.2682 |
| Arman’s repair-and-complete policy | 0.0360 / 0.2840 |

239 users produced a ranking accepted by the course parser.

### Shared cohort with valid Qwen predictions

187 users produced a valid ranking before fallback in all four course pools. 20 had June purchases.

| Candidate pool | Initial | BPR-MF | Session 2 Qwen |
| --- | ---: | ---: | ---: |
| Popularity | 0.0301 / 0.2815 | 0.0305 / 0.2855 | 0.0197 / 0.1845 |
| Course CBF | 0.0392 / 0.3663 | 0.0431 / 0.4028 | 0.0347 / 0.3248 |
| Latest buy | 0.0498 / 0.4652 | 0.0359 / 0.3355 | 0.0303 / 0.2837 |
| Latest buy or sell | 0.0486 / 0.4542 | 0.0359 / 0.3355 | 0.0281 / 0.2623 |

Inference used Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` with unquantized bfloat16 weights, greedy decoding and thinking disabled. MLX 0.32.5 and MLX-LM 0.32.2 used batch sizes 16 for Session 2 and 4 for the course ranker.

[Aggregate JSON](alina_d300.json). The independent verifier recomputed the metrics from saved ranks and raw June transactions.

## Reproduce

Run the starter and `alina_d100.py` with the same `--max-users` value. Set `--cache-root` to the shared generation cache to reuse exact responses for overlapping users. The D100 notes list the model, environment and verification commands. [D100 reproduction instructions](ALINA_D100.md#reproduce)

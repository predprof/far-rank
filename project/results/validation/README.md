# Official reference results

These are the instructor's reference results from
`FAR_Trans_GSB_FKN_Final_433_v2`, using `reference_metrics/result.json` and the
supplied reference predictions. They provide comparison baselines for the
team's final experiments.

Evaluation protocol:

- All **433 official users** from `users.txt`.
- Cutoff: **2021-09-01**; evaluation window: **[2021-09-01, 2021-10-31)** (60 days).
- **785 eligible assets**, with repeat purchases allowed.
- Primary metric: mean **nDCG@10 across all 433 users**.

| Reference method | Mean nDCG@10 (full precision) |
|---|---:|
| Popularity (`popularity`) | 0.21638089490466908 |
| CBF (`cbf`) | 0.19189156453440592 |
| Latest Buy (`latest_buy`) | 0.5017324973355878 |
| Latest Buy or Sell (`latest_buy_or_sell`) | 0.4875304836369749 |
| Original-text TF-IDF CBF (`original_text_cbf`) | 0.34986846531765775 |
| Qwen3-1.7B Encoder (`llmrec_encoder`) | 0.3536965659266998 |

All 433 users have nonempty ground truth, so the all-user and nonempty-user
means are identical. Scores may be rounded to four decimal places in report
tables; full precision is retained above.

The supplied predictions were rescored with the official
`fkn_final_evaluate.py` on **11 December 2026**. All six scores matched the
package results exactly. This verification used existing predictions and
required no new model training or inference.

The official cohort is buyer-conditioned. Compare these scores only with
results obtained under the same official protocol, keeping development
results separate.

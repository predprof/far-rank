# LLM Re-Ranking for Financial Asset Recommendation on FAR-Trans
Team name: FAR-Rank

## Research question

We originally asked whether an LLM re-ranker improves nDCG@10
over Bayesian Personalized Ranking matrix factorization (BPR-MF)
for FAR-Trans users with sparse purchase histories (1–3 prior
purchases), using identical candidate assets and information
available before the prediction cutoff.

Our development experiments revealed that only 5 of the 165
users with sparse histories made eligible purchases during the
evaluation window, limiting the reliability of this comparison.
We retained the original question as a secondary analysis.
Among the 16 such users in the official 433-user cohort,
Qwen with output repair scored below BPR-MF on both candidate
pools, although the small sample limits the conclusions.

These development findings motivated a broader research question,
which became the primary focus of our final study:

> Does an LLM re-ranker provide a larger incremental gain
> in nDCG@10 over a popularity-based candidate ranking than
> over one that already prioritizes the user's most frequently
> purchased assets?

On the 433 official buyers, Qwen with output repair improved
nDCG@10 by 0.1390 on the popularity-based ranking and decreased
it by 0.0115 on the history-first ranking. A deterministic
recency-based ranker outperformed Qwen in both settings,
highlighting the importance of accounting for simple
personalization strategies when evaluating LLM rerankers.

Full results, methods and limitations are in the final paper:
[`project/reports/far-rank-review.pdf`](project/reports/far-rank-review.pdf)
([source](project/reports/far-rank-review.tex)).

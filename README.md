# LLM Re-Ranking for Financial Asset Recommendation on FAR-Trans
Team name: FAR-Rank

Main research question
> We test whether an LLM re-ranker improves nDCG@10 over matrix factorization
> trained with Bayesian Personalized Ranking, for FAR-Trans users with sparse
> purchase histories (1–3 prior purchases), using identical candidate assets
> and information available before the prediction cutoff. On the 16 such
> users in the official 433-user cohort, the LLM re-ranker trails BPR-MF on
> both candidate pools tested — consistent with an earlier, independent
> finding on a smaller sample (Session 2).
>
> Investigating this led to a broader question, tested as primary on all 433
> official buyers in the final paper: does an LLM re-ranker's incremental
> gain over the initial candidate order depend on how much that order
> already reflects repeat-purchase behavior? It does — and much of that
> dependence is reproducible by purchase recency alone, with no language
> model involved (`Folder/far-rank-review.pdf`, outside this repository).

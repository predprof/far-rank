# FAR-Trans Session 3 development results

## Protocol

The course's fixed D100 split contains 100 warm users selected by the starter's seed-42 SHA-256 order, with a cutoff of 1 June 2021 and a 30-day future-Buy window ending 1 July exclusive. All comparisons use 767 eligible assets, allow repeat purchases, and score top-ten rankings from 50 candidates. The all-user mean counts empty ground truth as zero. The second mean covers the 11 users with eligible June purchases. These are development scores.

Protocol hash `50efd4aeb415ba6f0c66dd0793a7c2033cdc32a42b86b58eebbca3e81eaf3417`. The code is based on FAR-Rank `01247458f5c7bd884b454a12695ad6b4ae0beecf` and the course starter at `799e54c0493cf7e2b014152548ae5c18ee24a8f5`.

## Four baselines and Session 2 reranking

Each cell shows mean nDCG@10 for all users / users with non-empty truth. For the four course baselines the initial top ten equals the published baseline for every user. Every pool also has the same frozen BPR-MF model and the Session 2 repeat-first control. The Session 2 reranker reuses the BPR scores, historical purchase flags, hashed alias presentation, prompt, parser, and BPR fallback from the earlier experiment. The extra frequency-seeded pool comes from Arman's Session 3 work.

| Retrieval pool | Initial order | BPR-MF | Repeat-first | Session 2 Qwen | Oracle | Reachable pairs | Valid Qwen ranks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Popularity | 0.0286 / 0.2599 | 0.0245 / 0.2226 | 0.0260 / 0.2365 | 0.0245 / 0.2225 | 0.1000 / 0.9091 | 17/18 | 81/100 |
| Course CBF | 0.0201 / 0.1827 | 0.0268 / 0.2435 | 0.0281 / 0.2550 | 0.0302 / 0.2749 | 0.0492 / 0.4469 | 6/18 | 86/100 |
| Latest buy | 0.0277 / 0.2520 | 0.0245 / 0.2226 | 0.0260 / 0.2365 | 0.0277 / 0.2521 | 0.1000 / 0.9091 | 17/18 | 84/100 |
| Latest buy or sell | 0.0271 / 0.2464 | 0.0245 / 0.2226 | 0.0260 / 0.2365 | 0.0239 / 0.2169 | 0.1000 / 0.9091 | 17/18 | 83/100 |
| Own frequency → popularity | 0.0382 / 0.3474 | 0.0245 / 0.2226 | 0.0260 / 0.2365 | 0.0277 / 0.2521 | 0.1000 / 0.9091 | 17/18 | 84/100 |

The archived Session 2 CBF-pool Qwen score was 0.0313 / 0.2845. The fresh D100 CBF-pool run scored 0.0302 / 0.2749. This run used batched MLX. The archived run used PyTorch MPS. BPR-MF on the CBF pool reproduced at 0.0268 / 0.2435.

The course-provided Qwen reranker scored 0.0201 / 0.1827 on the same CBF pool with 77/100 accepted rankings. Arman's repair-and-complete policy on those same generations scored 0.0205 / 0.1861.

## LLM-assisted retrieval ablation

The course LLMRec-inspired encoder generates a paraphrase of each asset's pre-cutoff metadata. The control uses TF-IDF on the original metadata. The intervention adds a separately normalized TF-IDF view of the paraphrase. Both use identical count-weighted Buy histories, cosine ranking, candidate budgets, BPR factors, and reranker settings. This isolates the effect of the generated text on retrieval and tests the reranker on both sets.

| Retrieval pool | Initial order | BPR-MF | Repeat-first | Session 2 Qwen | Oracle | Reachable pairs | Valid Qwen ranks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original-text TF-IDF | 0.0235 / 0.2140 | 0.0292 / 0.2659 | 0.0303 / 0.2756 | 0.0216 / 0.1964 | 0.0761 / 0.6921 | 14/18 | 87/100 |
| Qwen-augmented TF-IDF | 0.0254 / 0.2306 | 0.0291 / 0.2642 | 0.0303 / 0.2756 | 0.0200 / 0.1819 | 0.0761 / 0.6921 | 14/18 | 86/100 |

Qwen rewrote the text for 387 of 767 assets and returned the exact original for 380. The length check triggered 0 fallbacks. The experiment checked format and cutoff provenance. Factual accuracy across all generated descriptions remains unverified.

## Non-empty Qwen predictions

A valid prediction is a parsed list of ten unique in-pool assets before fallback. After fallback, every evaluated recommendation is non-empty. The table below uses the same users for all four pools, requiring a valid Qwen ranking on each. It is conditional on model output. Within this group, nDCG is again shown for all users / users with eligible June purchases.

| Retrieval pool | Initial order | BPR-MF | Qwen |
|---|---:|---:|---:|
| Popularity | 0.0365 / 0.4080 | 0.0291 / 0.3250 | 0.0280 / 0.3129 |
| Course CBF | 0.0209 / 0.2337 | 0.0325 / 0.3625 | 0.0365 / 0.4077 |
| Latest buy | 0.0286 / 0.3188 | 0.0291 / 0.3250 | 0.0237 / 0.2647 |
| Latest buy or sell | 0.0273 / 0.3045 | 0.0291 / 0.3250 | 0.0179 / 0.2003 |

The shared valid-output cohort has 67 users, 6 with eligible June purchases. Per-pool valid-only means, exact fallback reasons, and sparse-user metrics are in [the aggregate JSON](alina_d100.json).

## Failures and verification

| Retrieval pool | Session 2 Qwen fallbacks |
|---|---:|
| Popularity | 15 expected exactly ten aliases, 4 invalid alias |
| Course CBF | 12 expected exactly ten aliases, 2 duplicate alias |
| Latest buy | 13 expected exactly ten aliases, 3 invalid alias |
| Latest buy or sell | 13 expected exactly ten aliases, 3 invalid alias, 1 duplicate alias |
| Own frequency → popularity | 13 expected exactly ten aliases, 3 invalid alias |
| Original-text TF-IDF | 9 expected exactly ten aliases, 3 invalid alias, 1 duplicate alias |
| Qwen-augmented TF-IDF | 10 expected exactly ten aliases, 4 invalid alias |

D100 contains 54 users with one to three historical Buy events. Only 1 had an eligible June purchase. On the first labelled sparse user, CBF's 50 candidates contained the one relevant asset. Its BPR and Qwen hit ranks were [4] and [2], respectively. With ideal DCG 1.0, the corresponding nDCG values are 0.4307 and 0.6309. This is a worked example for student verification.

The independent verifier recalculated both nDCG means from saved ranks and raw June transactions. It also checked response acceptance, every Session 2 BPR fallback, and candidate reachability.

## Reproduce

Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, unquantized bfloat16, greedy, thinking disabled. Hardware was Apple M2 Pro with 16 GB unified memory. The run used Python 3.13.11, NumPy 2.4.2, MLX 0.32.5 and MLX-LM 0.32.2. Pip installation and downloading model weights are outside the measured runtime. Data and input preparation took 3.7 s, BPR training took 4.8 s, model loading took 1.6 s, and the finishing invocation took 831.3 s with earlier responses read from the cache. A Metal out-of-memory error on the longer course prompts was resolved by reducing the course batch to 4. Accumulated time inside generation was 556.1 s for the Session 2 reranker, 183.2 s for paraphrasing and 816.8 s for the course-provided reranker.

From the FAR-Rank checkout, set `DATA` to the FAR-Trans directory, `STARTER` to the pinned course repository's `project/far-trans` directory, and `MODEL` to the local pinned snapshot. `OUT` is the output directory.

```sh
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B "$STARTER/starter.py" run --data-dir "$DATA" \
  --cutoff 2021-06-01 --horizon-days 30 --cohort warm --max-users 100 \
  --candidate-count 50 --output-dir "$OUT/baseline"
python -B session3-retrieval/alina_d100.py --data-dir "$DATA" \
  --starter-dir "$STARTER" --output-dir "$OUT" --model-path "$MODEL"
python -B session3-retrieval/verify_alina_d100.py "$OUT" "$DATA"
```

[Homework brief](https://github.com/dryjins/RecSys-LLMs/blob/799e54c/project/far-trans/instructions/homework3.md) · [Arman's Session 3 results](https://github.com/predprof/far-rank/commit/8a2ceb8873bf9712a579f71f2b7c335713350630) · [Pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) · [MLX-LM implementation](https://github.com/ml-explore/mlx-lm)

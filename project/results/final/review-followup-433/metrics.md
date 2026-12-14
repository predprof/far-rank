# Review follow-up: non-LLM controls and a repair validity audit

Over all 433 official users.

## Recency alone already shows the P/H pattern

| Pool | Initial | Recency | Gain | 95% CI |
|---|---:|---:|---:|---|
| `pop` | 0.216381 | 0.476785 | +0.2604 | [+0.2349, +0.2860] |
| `own_freq_then_pop` | 0.462952 | 0.505654 | +0.0427 | [+0.0242, +0.0611] |

Difference of Recency's own gains, P minus H: **+0.2177** (95% CI [+0.1932, +0.2421]). No Qwen call is involved in this contrast.

## A fusion control with no Qwen component

Recency + Initial-H fused at the selected weight (50/50), with the Qwen component replaced by the pool's own unranked order:

| Method | Mean nDCG@10 |
|---|---:|
| Recency alone | 0.505654 |
| Recency + Initial H fusion (no Qwen) | 0.512733 |
| Real hybrid (Recency + Qwen Strict) | 0.507261 |

| Contrast | Gain | 95% CI |
|---|---:|---|
| Real hybrid minus no-Qwen fusion | -0.0055 | [-0.0138, +0.0027] |
| No-Qwen fusion minus Recency alone | +0.0071 | [-0.0055, +0.0200] |

## Repair validity breakdown (Strict valid vs. fallback)

| Pool | Recovered from fallback | Valid, unchanged | Valid, changed (improved/tied) | Valid, changed (degraded) |
|---|---:|---:|---:|---:|
| `pop` | 196 | 237 | 0 | 0 |
| `own_freq_then_pop` | 55 | 376 | 1 | 1 |

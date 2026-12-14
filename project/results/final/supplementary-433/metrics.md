# Supplementary tables (paper Tables IV-VI)

Mean nDCG@10 over all 433 official users. Hybrid: `own_freq_then_pop/hybrid_strict_r50_q50`, mean 0.507261.

## Table IV: paired gains of the selected hybrid

| Comparator | Mean | Gain | 95% CI | p (Holm) |
|---|---:|---:|---|---:|
| recency | 0.505654 | +0.0016 | [-0.0095, +0.0129] | 0.7796 |
| qwen_strict | 0.451059 | +0.0562 | [+0.0453, +0.0671] | 0.0001 |
| initial_h | 0.462952 | +0.0443 | [+0.0302, +0.0583] | 0.0001 |
| bpr_mf | 0.296913 | +0.2103 | [+0.1864, +0.2345] | 0.0001 |
| latest_buy | 0.501732 | +0.0055 | [-0.0064, +0.0176] | 0.7407 |
| latest_buy_or_sell | 0.487530 | +0.0197 | [+0.0054, +0.0339] | 0.0185 |

## Table V: reachability, oracle ceiling, repeat-purchase decomposition

| Pool | Reachable pairs | No-reachable users | Oracle mean |
|---|---:|---:|---:|
| `pop` | 1665/2374 (70.1%) | 11 | 0.8151 |
| `own_freq_then_pop` | 1963/2374 (82.7%) | 1 | 0.8904 |

| Pool | Wins / ties / losses vs. initial | Gain, repeat purchases | Gain, new purchases |
|---|---|---:|---:|
| `pop` | 295 / 79 / 59 | +0.1510 | -0.0120 |
| `own_freq_then_pop` | 138 / 131 / 164 | -0.0111 | -0.0004 |

## Table VI: Qwen repair versus BPR-MF for 16 sparse histories

| Pool | Initial | BPR-MF | Repair | Difference | 95% CI |
|---|---:|---:|---:|---:|---|
| `pop` | 0.0932 | 0.2863 | 0.1040 | -0.1823 | [-0.3828, +0.0280] |
| `own_freq_then_pop` | 0.2237 | 0.2915 | 0.1264 | -0.1651 | [-0.3293, -0.0325] |

# FAR-Rank final project

Alina and Arman's final-project workspace. All new code, documentation and
results live here; Session 2 and Session 3 remain unchanged homework archives.

## Layout

```text
project/
├── algorithms/              # candidate pools, BPR and Qwen response policies
├── evaluation/              # controls, generation and paired comparisons
├── tests/                   # protocol, reranking and bootstrap checks
├── requirements.txt
├── configs/                 # reserved for later LLM configuration
├── scripts/                 # reserved for later experiment commands
├── reports/                 # paper and presentation
└── results/
    ├── development/         # development experiments only
    ├── final/               # official aggregate results and run metadata
    ├── validation/          # instructor's reference-score summary
    └── local/               # ignored: candidates, caches and user-level CSVs
```

Personal planning notes under `reports/planning/` and user-level artifacts stay
local. The project reuses the Session 2 repair policy and Session 3 controls.

## Official protocol and paths

Use the instructor's **FAR_Trans_GSB_FKN_Final_433_v2** package and the original
FAR-Trans dataset. Paths are explicit command-line arguments; no temporary
course-repository symlink or machine-specific directory is required. For the
commands below, place the extracted folders beside the repository:

```text
workspace/
├── far-rank/
├── FAR-Trans/
└── FAR_Trans_GSB_FKN_Final_433_v2/
    ├── protocol.json
    ├── users.txt
    ├── fkn_final_evaluate.py
    ├── far_trans_starter/starter.py
    └── far_trans_llm_baselines/
```

Run commands from the repository root. You can supply other relative locations
through `--data-dir` and `--package-dir`. Directory paths are not written into
published metadata. The pipeline reads the official protocol and verifies its
SHA-256, the exact user-list checksum and all four dataset checksums.

- All **433 IDs**, in the supplied order; no sampling or `max-users` option.
- Inputs strictly before **2021-09-01**.
- Evaluation **[2021-09-01, 2021-10-31)**, 60 days.
- **785 eligible assets**, repeats allowed, 10 unique recommendations per user.
- Exact duplicate transactions and reconstructed initial positions excluded by
  the provided loader. BPR uses unique pre-cutoff user-item pairs, so exact
  duplicate transactions cannot change its training pairs.
- Generation loads a zero-day target horizon. Future purchase labels are loaded
  only after predictions have been saved and validated.

## Reproduce the controls

Python 3.11+ and NumPy are sufficient; no LLM weights are required. The recorded
run environment is included in the aggregate JSON. Create an environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r project/requirements.txt
```

Generate all five existing pools and their initial/BPR controls, and recompute
all four classical baselines:

```bash
PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
.venv/bin/python -m project.evaluation.official \
  --package-dir ../FAR_Trans_GSB_FKN_Final_433_v2 \
  --data-dir ../FAR-Trans \
  --run-dir project/results/local/controls-433 \
  --summary project/results/final/controls-433/metrics.json
```

The five pools are `cbf`, `pop`, `own_then_cbf`, `own_then_pop` and
`own_freq_then_pop`. Each contains **50 ordered candidates**. Their definitions
and tie rules are imported from Arman's
[`pools.py`](../session3-retrieval/pools.py); the two recency-seeded pools retain
its descending-ISIN tie rule for same-day purchases. This differs from the
instructor's ascending-ISIN rule for `latest_buy`, which is computed separately.

`initial_order_first10` takes the exact first ten saved candidates.
[`mf.py`](../session3-retrieval/mf.py) trains BPR **once** on all eligible
pre-cutoff user-item pairs, then reranks each pool with that same model.
Defaults are unchanged: 32 factors, 10 epochs, learning rate 0.05,
regularization 0.01 and seed 42. A user absent from BPR training keeps the
pool's initial top ten; the actual count is recorded per pool.

These controls extend the existing development experiments to the official
protocol. The official scores must not be used to tune parameters or select
new variants. No LLM is run by this command.

## Cache and evaluation guarantees

A complete run produces local `pools.json`, `predictions.csv` (14 methods) and
`manifest.json`. Repeating the command validates and reuses the saved
predictions, then evaluates them again; it does not retrain BPR.

Reuse requires identical protocol, data hashes, candidate budget, BPR settings,
source-file hashes, Python/NumPy versions and recorded runtime settings. The
manifest also binds the exact candidate order and prediction files by SHA-256.
A changed, incomplete or corrupted run is rejected; use a new empty run
directory instead. An interrupted writer is not silently resumed.

Every expected method must cover exactly the official user set. The supplied
CSV parser checks ranks 1–10, uniqueness and asset eligibility. Pool methods
also must stay inside their saved candidates, and the initial control must
preserve their order. Missing users are errors, never a smaller denominator.
The primary nDCG@10 mean always includes all 433 users.

## Recency and Qwen hybrid

The [hybrid report and reproduction commands](reports/hybrid.md) cover the
[16 development configurations](results/development/hybrid-d300/grid.csv) and
the [single official evaluation](results/final/hybrid-433/metrics.json).
The best D300 hybrid gave equal weight to Recency and Qwen Strict on
`own_freq_then_pop`. It scored **0.507261 nDCG@10** on 433 users. The paired
difference from Recency was +0.001608 (95% interval −0.009530 to +0.012941).
This exploratory result leaves the benefit of adding Qwen uncertain.

## Paired Qwen comparison

The [paired analysis](reports/paired-433.md) compares the original candidate
order, BPR-MF, Qwen strict and Qwen repair on the same 433 users. It includes
the [gain chart](results/final/paired-433/gains.svg), [aggregate intervals](results/final/paired-433/metrics.json)
and commands to reproduce the comparison from frozen responses.

Relative to each pool's initial top ten, Qwen with repair changed mean
nDCG@10 by **+0.1390** on `pop` and **−0.0115** on `own_freq_then_pop`.
The difference in gains was **+0.1505** (paired 95% CI **[+0.1301, +0.1707]**).
The history-first estimate is compatible with zero.

## Export one method

The multi-method local CSV is for comparison, not submission. After the team
has selected a method from development evidence, repeat the run command with
`--export-method '<pool>/initial_order_first10'` or another supported method.
This writes `project/results/local/controls-433/submission/predictions.csv`
with one method, the header `method,user_id,rank,ISIN` and **4,330 data rows**.
Validate that exact file with the instructor's standalone command:

```bash
.venv/bin/python ../FAR_Trans_GSB_FKN_Final_433_v2/fkn_final_evaluate.py \
  --data-dir ../FAR-Trans \
  --predictions project/results/local/controls-433/submission/predictions.csv
```

## Checks

```bash
FAR_TRANS_PACKAGE=../FAR_Trans_GSB_FKN_Final_433_v2 \
FAR_TRANS_DATA=../FAR-Trans PYTHONHASHSEED=42 \
.venv/bin/python -m unittest discover -s project/tests -v
```

Set `FAR_TRANS_PACKAGE` to run the CSV checks against the real official parser;
without it, those integration checks are explicitly skipped. `FAR_TRANS_DATA`
enables checks on the saved run, including a fresh rerun and standalone
official evaluation of every method. Tests cover cache
identity and corruption, missing users/methods, duplicate ranks/assets,
candidate membership, initial ordering and generation without future labels.

## Official results

Computed on **12 December 2026**, using implementation commit
`8877af521f0a75032df741728a5ee3c26e41a152`. Full-precision aggregate results,
configuration, data and source hashes are saved in
[`results/final/controls-433/metrics.json`](results/final/controls-433/metrics.json).
The environment was Python **3.13.11**, NumPy **2.4.2**, Darwin/arm64,
`PYTHONHASHSEED=42`, with OpenBLAS/OMP thread limits set to 1.

Each cell below is mean nDCG@10 over the same **433 users**; displayed values
are rounded to six decimal places. Every user has nonempty official truth.

| Candidate pool (50 assets) | Initial order, first 10 | BPR-MF |
|---|---:|---:|
| `cbf` | 0.191892 | 0.255923 |
| `pop` | 0.216381 | 0.294240 |
| `own_then_cbf` | 0.503136 | 0.357625 |
| `own_then_pop` | 0.502375 | 0.296890 |
| `own_freq_then_pop` | 0.462952 | 0.296913 |

| Recomputed classical baseline | Mean nDCG@10 |
|---|---:|
| Popularity | 0.216381 |
| CBF | 0.191892 |
| Latest Buy | 0.501732 |
| Latest Buy or Sell | 0.487530 |

All four classical scores exactly match the instructor's full-precision
references. BPR improves the popularity and CBF initial orders, but reduces
quality for all three history-seeded pools in this run. The team did not use
these official scores to select a submission method.

BPR trained on **11,936 historical users**, **785 assets** and **43,776 unique
user-item pairs**. All 433 evaluation users were present in training, so there
were **zero cold-user fallbacks** in every pool. The controls run required no LLM inference.

The original uncached run took **11.588 s** from the start of the runner to
validated predictions for all 14 methods: **4.283 s** for input checks, data
loading and pool construction, **6.032 s** for BPR training, **0.029 s** for
reranking all pools, and **1.244 s** for writing and validating artifacts.
Excluding training, generation took **5.556 s**. These measurements include
preprocessing and disk export, exclude interpreter/import startup and later
truth loading/scoring, and are local timings for the whole comparison, not
official tie-break timings for a single method. A cache hit reuses the original
generation timings and is explicitly labelled in its summary.

Validation: the standalone instructor evaluator produced exactly the same
scores for all **14 methods**. The BPR training-pair set also matched the
official loader's deduplicated historical interactions. A fresh rerun and
cache reuse are checked by the reproducibility test above.

The instructor's six supplied reference scores are listed separately in
[results/validation/README.md](results/validation/README.md).

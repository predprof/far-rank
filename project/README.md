# FAR-Rank final project

[Team repository](https://github.com/predprof/far-rank) · [Project on main](https://github.com/predprof/far-rank/tree/main/project) · [Paper](reports/far-rank-review.pdf) · [Final predictions](results/final/hybrid-433/predictions.csv) · [Official metrics](results/final/hybrid-433/metrics.json)

Alina and Arman's final method is **Recency + Qwen Strict (50/50)**.
It ranked ten assets for each of the 433 official users and scored
**0.507261 nDCG@10**. The method ID is `own_freq_then_pop/hybrid_strict_r50_q50`.

The [code and results snapshot](https://github.com/predprof/far-rank/tree/178d368459f6077f491886072ad6c3add2082571/project)
at commit `178d368459f6077f491886072ad6c3add2082571` includes the
[hybrid implementation](https://github.com/predprof/far-rank/commit/ac692d4a2cb3022a075aec16171fb83122877be5),
the frozen development choice, the submitted CSV and the paper.

- **Check the submitted score** with the [official evaluator](#verify-the-submitted-csv). This needs no model weights.
- **Rebuild the predictions** by following [setup](#environment), [controls](#reproduce-the-controls) and [final predictions](#reproduce-the-final-predictions). Only the history-first pool needs Qwen.
- **Repeat the experiments** using the [development grid](#development-selection), [two-pool comparison](#paired-qwen-comparison) and [tests](#checks).

## Layout

```text
project/
├── README.md
├── requirements.txt         # Python packages for generation and scoring
├── algorithms/              # pools, BPR, Recency, Qwen policies and rank fusion
├── evaluation/              # controls, Qwen runner, hybrid, comparisons and audits
├── tests/                   # unit tests and official-protocol integration checks
├── configs/                 # reserved, settings are passed on the command line
├── scripts/                 # reserved, run Python modules from the repository root
├── reports/                 # paper (PDF and LaTeX), paired and hybrid analyses
└── results/
    ├── development/         # D300 grid and frozen hybrid selection
    ├── final/               # official metrics, comparisons and submission CSV
    ├── validation/          # instructor's reference scores
    └── local/               # ignored pools, generations, caches and replay outputs
```

Clone the full repository. The runners import the original
[Session 2 repair policy](../session2-ranker/repair.py),
[Session 3 pools](../session3-retrieval/pools.py) and [BPR-MF](../session3-retrieval/mf.py).
Raw Qwen responses and intermediate user-level files stay local.

## Official protocol and paths

Place the extracted [FAR-Trans dataset](https://researchdata.gla.ac.uk/1658/)
and the instructor's **FAR_Trans_GSB_FKN_Final_433_v2** package beside the
repository. Run all commands from the `far-rank/` root.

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

The runner checks the protocol, official user list and four data files by SHA-256.
It builds candidates from purchases before the **2021-09-01** cutoff with a
zero-day target horizon. The official evaluation covers **1 September through
30 October 2021** inclusive. It uses all **433 users** in the supplied order
and **785 eligible assets**. Each user receives ten distinct assets, including
previously purchased assets when relevant. The loader excludes duplicate
transactions and reconstructed initial positions. Generation never uses
future purchases.

## Verify the submitted CSV

The unmodified FKN v2 evaluator uses the Python standard library. Run this
check directly with Python 3.13, even if you have no saved generations.

```bash
python3.13 -B ../FAR_Trans_GSB_FKN_Final_433_v2/fkn_final_evaluate.py \
  --data-dir ../FAR-Trans \
  --predictions project/results/final/hybrid-433/predictions.csv
```

Compare the file and evaluator output with these values.

| Check | Expected value |
|---|---|
| Header | `method,user_id,rank,ISIN` |
| Coverage | 433 users × 10 ranks = 4,330 data rows |
| Mean nDCG@10 | `0.5072612505458484` |
| SHA-256 | `1d7180e9b844df1f07784561cf902d6df0617229cb45bc1dde1021b8efdb09d3` |

## Environment

Use **CPython 3.13.3** on Apple Silicon with MPS to reproduce the Qwen run.
Make sure `python3.13` resolves to that interpreter. Create the environment once
and activate it in each new shell before running the commands below.

```bash
python3.13 --version
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r project/requirements.txt
python -m pip check
```

[requirements.txt](requirements.txt) pins the generation and paired-analysis
environment. The same environment can rebuild the controls and combine saved
responses. For a CPU-only replay from saved outputs, installing just
`numpy==2.4.2` in the environment is sufficient. If you check out the
historical code snapshot above, keep a copy of the requirements file next
to this README for installation. The older file lists only NumPy.

| Original run | Python | Packages |
|---|---|---|
| [Candidate pools and controls](results/final/controls-433/metrics.json) | 3.13.11 | NumPy 2.4.2 |
| [Qwen generation and paired analysis](results/final/paired-433/metrics.json) | 3.13.3 | NumPy 2.4.2, PyTorch 2.15.0, Transformers 4.57.6 |
| [D300 selection](results/development/hybrid-d300/metrics.json) and [official fusion](results/final/hybrid-433/metrics.json) | 3.13.7 | NumPy 2.4.6 |

## Reproduce the controls

Generate all five 50-asset pools, their initial and BPR rankings, and four
classical baselines. This step requires Git and NumPy. It makes no model calls.

```bash
PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -B -m project.evaluation.official \
  --package-dir ../FAR_Trans_GSB_FKN_Final_433_v2 \
  --data-dir ../FAR-Trans \
  --run-dir project/results/local/controls-433 \
  --summary project/results/local/controls-433/metrics.json
```

The run saves `pools.json`, `predictions.csv` (14 methods) and `manifest.json`
in `project/results/local/controls-433/`. The Qwen runner checks the SHA-256
of the ordered pools. Repeating the controls command reuses a complete run
after checking the inputs, source files, Python and NumPy versions, settings
and artifact hashes. Use a fresh run directory if those change or a run is
incomplete. Pass the same `--run-dir` to subsequent commands.

## Reproduce the final predictions

Run the [controls](#reproduce-the-controls) first. The official run reads the
[frozen D300 choice](results/development/hybrid-d300/metrics.json).
It needs only `own_freq_then_pop`. The D300 archive and the `pop` run are
optional experiments.

### Generate Qwen rankings

If you already have the four original files (`identity.json`, `generation_meta.json`,
`generations.jsonl`, `responses.jsonl`), place them in
`project/results/local/own-freq-then-pop-433/` and [skip to fusion](#combine-and-validate).
The repository excludes these files.

For a fresh run, cache the exact model revision once. The instructor's runner
loads the model and tokenizer from the local Hugging Face cache.

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen3-1.7B",
    revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    allow_patterns=["*.json", "*.safetensors", "merges.txt"],
)
PY
```

Generate one response per user. Repeating the same command resumes an interrupted
run. Keep the same environment and cache location throughout.

```bash
python -B -m project.evaluation.llm_official \
  --package-dir ../FAR_Trans_GSB_FKN_Final_433_v2 \
  --data-dir ../FAR-Trans \
  --run-dir project/results/local/controls-433 \
  --pool own_freq_then_pop --candidate-count 50 --history-events 15 \
  --model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --device mps --max-new-tokens 512 \
  --output-dir project/results/local/own-freq-then-pop-433
```

Qwen uses greedy FP32 decoding on Apple MPS with thinking disabled. The prompt
includes 50 candidates, up to 15 recent buys and historical buy counts.
The runner halves the number of count entries until the prompt and the
512-token output allowance fit within 8,192 tokens. This shortened **79 of 433**
histories and left all candidate lists intact. To check inputs without loading
the model, append `--prepare-only` to the generation command. This writes
full-history prompts before the tokenizer checks the context budget.

### Combine and validate

1. [History-first retrieval](../session3-retrieval/pools.py)
   orders past purchases by frequency and fills the remaining slots by popularity.
2. [Recency](algorithms/prompt_recency.py) reads the same prompt
   as Qwen. It takes the most recent distinct purchases first, then fills from
   purchase counts and the original candidate order.
3. [Qwen Strict](algorithms/rerank.py) accepts ten distinct in-pool
   assets. Invalid outputs trigger the original first ten for the Qwen component.
   We recorded **55 invalid outputs** and **55 fallbacks** across 433 users.
   The first error was an out-of-pool identifier for 16 users and a duplicate for 39.
4. [Weighted Borda fusion](algorithms/rank_fusion.py) gives each list equal
   weight. Ranks 1 to 10 earn 10 to 1 points, missing assets get zero, and ties follow
   the original candidate order. All 433 users go through fusion, including
   the 55 fallbacks.

The hybrid runner checks the source hashes and reconstructed prompts, writes
the rebuilt CSV under `results/local/` and scores it with the official evaluator.
It also refreshes `project/results/final/hybrid-433/metrics.json` in the
checkout. The committed prediction file remains the comparison target.

```bash
PYTHONHASHSEED=42 python -B -m project.evaluation.hybrid official \
  --package-dir ../FAR_Trans_GSB_FKN_Final_433_v2 \
  --data-dir ../FAR-Trans \
  --run-dir project/results/local/controls-433

cmp project/results/local/hybrid-433/predictions.csv \
    project/results/final/hybrid-433/predictions.csv
```

A successful `cmp` prints nothing. If a fresh generation differs, check the
model revision, device, software versions and [recorded hashes](results/final/hybrid-433/metrics.json).
The [standalone evaluator](#verify-the-submitted-csv) can score the rebuilt file
by changing `--predictions` to `project/results/local/hybrid-433/predictions.csv`.

## Development selection

The [hybrid study](reports/hybrid.md) was an exploratory follow-up to the
original paired comparison. We chose the largest unrounded mean nDCG@10
among [16 configurations](results/development/hybrid-d300/grid.csv) on June
D300. The selected 50/50 hybrid scored **0.052519** there. Only that hybrid
was evaluated on the official cohort. Its gain over Recency was **+0.001608**
(95% paired CI **[−0.009530, +0.012941]**). The interval includes zero.

To repeat the search, place the [eight Session 3 files](reports/hybrid.md#reproduction)
in `project/results/local/d300-session3/`. This command rewrites the development
grid and selection metadata in `results/development/hybrid-d300/`.

```bash
PYTHONHASHSEED=42 python -B -m project.evaluation.hybrid development \
  --package-dir ../FAR_Trans_GSB_FKN_Final_433_v2 \
  --data-dir ../FAR-Trans \
  --archive project/results/local/d300-session3
```

## Paired Qwen comparison

The [primary study](reports/paired-433.md) compares initial order, BPR-MF,
Qwen Strict and Qwen Repair on the same candidates within each pool. Repair
changed nDCG@10 by **+0.1390** on `pop` and **−0.0115** on `own_freq_then_pop`
relative to each pool's initial top ten. The paired difference in gains was
**+0.1505** (95% CI **[+0.1301, +0.1707]**). See the [gain chart](results/final/paired-433/gains.svg)
and [full results](results/final/paired-433/metrics.json).

To repeat the comparison, keep the history-first run above. Generate the
second pool with the same model and device, or place its four saved files
in `project/results/local/pop-433/`.

```bash
python -B -m project.evaluation.llm_official \
  --package-dir ../FAR_Trans_GSB_FKN_Final_433_v2 \
  --data-dir ../FAR-Trans \
  --run-dir project/results/local/controls-433 \
  --pool pop --candidate-count 50 --history-events 15 \
  --model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --device mps --max-new-tokens 512 \
  --output-dir project/results/local/pop-433
```

Run the three analyses against both sets of responses. Each writes a separate
local summary. The [supplementary tables](results/final/supplementary-433/metrics.md)
cover paired tests, reachability and sparse histories. The
[follow-up](results/final/review-followup-433/metrics.md) checks Recency,
fusion without Qwen and the effect of repairing invalid outputs.

```bash
inputs=(
  --package-dir ../FAR_Trans_GSB_FKN_Final_433_v2
  --data-dir ../FAR-Trans
  --run-dir project/results/local/controls-433
)
PYTHONHASHSEED=42 python -B -m project.evaluation.paired_comparison "${inputs[@]}" \
  --output project/results/local/paired_comparison/metrics.json
PYTHONHASHSEED=42 python -B -m project.evaluation.supplementary "${inputs[@]}" \
  --output project/results/local/supplementary/metrics.json
PYTHONHASHSEED=42 python -B -m project.evaluation.review_followup "${inputs[@]}" \
  --output project/results/local/review_followup/metrics.json
```

## Checks

After generating the controls, run the full suite with the official data.
It checks all 14 control scores against the course evaluator, repeats the
controls from scratch, verifies cache reuse and tests invalid rankings,
coverage, reranking, fusion and paired inference.

```bash
FAR_TRANS_PACKAGE=../FAR_Trans_GSB_FKN_Final_433_v2 \
FAR_TRANS_DATA=../FAR-Trans PYTHONHASHSEED=42 \
python -B -m unittest discover -s project/tests -v
```

For unit tests alone, run `python -B -m unittest discover -s project/tests -v`
with the two data path variables unset. The data-dependent checks will skip.

## Official results

The [control run](results/final/controls-433/metrics.json) used
[commit 8877af5](https://github.com/predprof/far-rank/commit/8877af521f0a75032df741728a5ee3c26e41a152)
on 12 December 2026. Each cell gives mean nDCG@10 over all 433 users.
`initial_order_first10` takes the first ten saved candidates in order.
BPR-MF scores all five pools with one model trained with 32 factors,
10 epochs, a 0.05 learning rate, 0.01 regularization and seed 42.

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

The four classical scores match the [instructor's references](results/validation/README.md)
at full precision. The official evaluator reproduced all 14 control scores.
The two recency-seeded pools break same-day ties by descending ISIN,
while the instructor's `latest_buy` uses ascending ISIN.

BPR trained on **11,936 historical users**, **785 assets** and **43,776 unique
user-item pairs**. A user absent from training keeps the pool's first ten
assets. All 433 users were in training, so there were **zero BPR fallbacks**.

The original uncached controls run took **11.588 s** across all 14 methods,
including **6.032 s** of BPR training. This measures preprocessing through
validation of the exported predictions. It excludes interpreter startup,
imports and subsequent scoring. Cache hits retain the original timings.

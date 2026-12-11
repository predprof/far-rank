# FAR-Rank final project

This is Alina and Arman's final-project workspace. Put new implementations,
experiments, checks, reports, and project results here. Write all project
content in English.

```text
project/
├── algorithms/          # models, retrieval, reranking, prompts, and fallback
├── evaluation/          # metrics, protocol checks, and prediction export
├── configs/             # data, model, and experiment configurations
├── scripts/             # preparation, execution, and artifact assembly commands
├── tests/               # algorithm and evaluation checks
├── reports/             # project paper and presentation
└── results/
    ├── development/     # development experiment aggregates
    ├── final/           # official evaluation aggregates and artifacts
    └── validation/      # official reference-score summary
```

`algorithms/`, `evaluation/`, `configs/`, `scripts/`, and `tests/` are prepared
for future work. The final pipeline has not yet been moved into them.
The existing `session2-ranker/` and `session3-retrieval/` directories remain
homework archives; their implementations and saved results are available for
deliberate reuse in the project later.

`reports/` will contain the paper and presentation. Working notes under
`reports/planning/` stay local and are excluded from Git.

The instructor's reference scores and evaluation settings are documented in
[results/validation/README.md](results/validation/README.md). Raw validation
and implementation-audit logs stay local and are excluded from Git.

Use a separate `results/development/<run-id>/` or `results/final/<run-id>/`
directory for each new run. Save aggregate metrics and metadata there:
configuration, data source/protocol, commit, model and revision, and runtime.
Keep development and official results separate. There are currently no new
final-project results in these directories.

Pass the dataset and model through configuration or command-line arguments;
do not hardcode machine-specific absolute paths into algorithms. Large caches,
raw responses, and artifacts containing user-level rows can be stored in
`results/local/`, which is excluded from Git. The final `predictions.csv` also
remains a local submission artifact.

# Final project workflow

- Perform all new final-project work inside `project/`.
- Write all project content in English, including documentation, reports, code comments, docstrings, configuration descriptions, and generated text. Preserve exact external identifiers, filenames, and source quotations when needed for attribution.
- The directory structure and responsibilities are described in `project/README.md`.
- `session2-ranker/` and `session3-retrieval/` contain homework materials. Change them only when the user explicitly requests it separately.
- Put algorithms in `project/algorithms/`, evaluation code in `project/evaluation/`, reports in `project/reports/`, and results in `project/results/`.
- Keep `project/reports/planning/` local and untracked; do not include these notes in commits or pull requests.
- Keep validation and implementation-audit logs local. Publish the instructor's reference scores in `project/results/validation/README.md` instead of committing raw logs.
- Keep project configurations, run commands, and tests inside the corresponding `project/` directories as well.
- Separate development and official results. Reports must identify the source, configuration, and commit for every result they use.

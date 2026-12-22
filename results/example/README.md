# Verified example experiment

December 21–22, 2026. Two Gemini Flash-Lite models, 40 tasks, three trials each.

- [Original experiment manifest](manifest.json) and [240 original raw responses](responses.jsonl)
- [Strict benchmark report](report.md), [summary](summary.csv), [paired interval](paired_accuracy.json)
- [Post-hoc sensitivity analysis](analysis/sensitivity.csv), [category counts](analysis/by_category.csv), [error breakdown](analysis/errors.csv), [paired intervals](analysis/paired_intervals.json)

Dataset SHA-256: `4540fe56b60c536f4ced43d5a11a49d21dbd4b639aa75b77a0de810fa536b128`

Original response-file SHA-256: `ec2a37bd124772e148c21b8fbc106a39d8755ee6dfe5bb160ce94b2eb63bf655`

The raw records and manifest were transferred byte-for-byte from the completed experiment, with no modified scores or new API requests. All 240 original scores were independently reproduced. Aggregate sensitivity results are explicitly post-hoc.

## Charts

![Strict and relaxed accuracy](figures/comparison.svg)

![Accuracy by category](figures/categories.svg)

![Reliability and consistency](figures/reliability_summary.svg)

![Accuracy difference intervals](figures/intervals.svg)

The SVGs are presentation summaries of the verified metrics. To regenerate the full toolkit-generated PNG charts (including latency distributions) and analysis from raw data, run from the repository root:

```sh
python3 -m llm_eval.cli report --results results/example
python3 -m llm_eval.cli analyze --results results/example
```

See the main README for scoring definitions and limitations.

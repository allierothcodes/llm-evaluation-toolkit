# LLM Evaluation Toolkit

A lightweight Python toolkit for reproducible language-model evaluation. It separates randomized repeated experiments, deterministic scoring, operational reliability and paired statistical inference.

## Results at a glance

A real Gemini Developer API experiment conducted December 21–22, 2026 evaluated two models on 40 original synthetic tasks with three repetitions per model (240 requests). The original dataset hash and all 240 recorded strict scores were independently verified.

| Metric | Gemini 3.1 Flash-Lite | Gemini 3.5 Flash-Lite |
|---|---:|---:|
| Attempts | 120 | 120 |
| Successful requests | 103 | 113 |
| Strict accuracy, all attempts | 68.3% | 68.3% |
| Relaxed accuracy, all attempts (post-hoc) | 80.8% | 83.3% |
| Strict accuracy, successful requests | 79.6% | 72.6% |
| Relaxed accuracy, successful requests (post-hoc) | 94.2% | 88.5% |
| Response consistency | 55.0% | 55.0% |
| Median successful-request latency | 1.29 s | 0.98 s |
| Reported total tokens (successful requests) | 4,181 | 5,747 |

**Interpretation.** The two models tied on strict end-to-end accuracy. Gemini 3.5 had fewer recorded request failures and lower observed median latency. Gemini 3.1 had higher accuracy among successful requests, which may reflect selection bias. Neither model demonstrated a clear accuracy advantage: the strict paired task-bootstrap difference (3.5 minus 3.1) was 0.0 percentage points (95% interval −13.3 to +13.3); post-hoc relaxed difference +2.5 pp (−9.2 to +15.0). These intervals are exploratory and are not equivalence tests.

![Strict and relaxed accuracy comparison](results/example/figures/comparison.svg)

See [example results](results/example/) for the original 240 response records, manifest, verified benchmark summary, error breakdown and additional charts. The full analysis can be reproduced without an API key.

## Experiment design

- 40 synthetic tasks: 10 each in quantitative reasoning, logic, information extraction and structured JSON.
- Two models, three trials each, identical tasks and a seeded randomized request order.
- Temperature 0.2, 512 maximum output tokens, sequential API calls, 15-second inter-request pause by default.
- Original strict scoring: decimal equivalence for numbers, case/whitespace normalization for text, canonical JSON with duplicate-key and nonfinite-constant rejection.
- API failures and non-complete generations count as incorrect in end-to-end accuracy. Conditional accuracy excludes API failures. Consistency is the share of tasks where all repeated successful, valid normalized answers agree, even if wrong.
- Post-hoc sensitivity analysis removes only full JSON Markdown fences and periods after yes/no answers. It does not change answer keys, extract answers from explanatory prose, or replace strict scores. JSON format compliance measures bare parseable JSON among successful JSON requests; it does not establish schema correctness.
- Paired bootstrap resamples task-level differences in average trial correctness (10,000 draws, seed 42), rather than treating repeated calls as independent tasks.

## Run locally

Python 3.11 or newer. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e '.[test]'
python3 -m pytest -q
```

### Reanalyze existing results without an API key

```sh
python3 -m llm_eval.cli report --results results/example
python3 -m llm_eval.cli analyze --results results/example
```

These commands require the original manifest and raw response records in the results directory. The second command verifies the dataset SHA-256, trial grid, and every original strict score, then writes separate sensitivity outputs under `analysis/`. It never overwrites the raw records or strict analysis.

### Run a new live experiment

Create a key in a **Free Tier** [Google AI Studio project](https://aistudio.google.com/api-keys). Verify that billing is disabled and both configured model IDs have free quota. Model availability and quotas can change. The confirmation flag is a manual attestation, not an independent billing check.

On macOS (zsh):

```zsh
read -s 'GEMINI_API_KEY?Gemini API key: '
export GEMINI_API_KEY
caffeinate -i python3 -m llm_eval.cli run --config config.yaml --confirm-free-plan
unset GEMINI_API_KEY
python3 -m llm_eval.cli report --results results/live
python3 -m llm_eval.cli analyze --results results/live
```

Keep the Mac plugged in and lid open; `caffeinate` prevents idle sleep, not lid-closure sleep. On other operating systems omit `caffeinate`. Never commit keys. The direct REST client does not automatically retry or fall back to paid providers. Quota/authentication errors stop the run; after resolving the problem, rerun the same command to resume. Do not run multiple processes against the same results directory. New runs print progress, rough remaining time and UTC timestamps. Older records lack per-request timestamps.

## Outputs and repository layout

| Location | Purpose |
|---|---|
| `config.yaml` | Model IDs, trial counts, seed and generation settings |
| `data/evaluation_tasks.jsonl` | Original synthetic tasks and answer key |
| `src/llm_eval/` | API transport, execution, scoring, metrics, reporting, audit |
| `tests/` | Offline tests, including guardrails and audit validation |
| `results/live/` | Git-ignored local experiment results |
| `results/example/` | Curated benchmark results |
| `manifest.json` / `responses.jsonl` | Experiment provenance and raw trial records |
| `summary.csv` / `paired_accuracy.json` / `figures/` | Original strict analysis and charts |
| `analysis/` | Post-hoc sensitivity CSVs, paired intervals, error breakdown and visualization |

## Limitations

This is a small, purposive synthetic benchmark, not a representative model leaderboard. Some prompts were ambiguous (e.g. store ID versus store name); original answers remain unchanged. Format failures and availability differ from reasoning failures. The original run recorded 11 HTTP 503 and 13 transport errors; the host Mac slept during execution, and historical records lack timestamps, so individual affected latency observations cannot be identified. Latency includes client/network overhead; it is not isolated inference speed. Costs are unverified and remain null; reported token counts are not a complete billing estimate. The experiment was run using a free-tier project as attested by the operator.

The evaluation prompts and expected answers are synthetic; the stored responses are real Gemini API outputs. Tests use artificial fixtures, not fabricated live model results. GitHub Actions runs tests without credentials.

## Portfolio summary

A Python toolkit for evaluating LLM accuracy, output compliance, consistency, reliability and latency with repeated randomized trials, deterministic scoring, task-level paired bootstrap inference, and reproducible reporting. A 240-request Gemini experiment illustrates how scoring choices and service availability can change apparent model performance.

## Copyright & usage

Copyright © 2026 Allie Roth. All rights reserved in original material to the extent those rights are held.

This repository is published for professional portfolio and technical evaluation purposes. No open-source license is granted. Except as permitted by applicable law, GitHub's Terms of Service, or applicable third-party licenses, reproduction, redistribution, modification and commercial use of the original material require prior written permission.

Third-party software remains subject to its own licenses. The included benchmark responses are Gemini API-generated outputs, identified as such in the experiment records; their use is subject to applicable [Gemini API terms](https://ai.google.dev/gemini-api/terms). This notice does not claim exclusive rights in third-party or AI-generated material.

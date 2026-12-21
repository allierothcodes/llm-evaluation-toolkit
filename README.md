# LLM Evaluation Toolkit

A lightweight, reproducible Python benchmark for comparing two language models on standardized, objectively scored tasks. It separates experimental execution, deterministic scoring and statistical reporting.

**Status:** offline tests verified locally; live Gemini results pending. No model-performance findings are claimed yet.

## Experiment

40 original synthetic tasks (10 each: quantitative reasoning, logic, extraction and structured JSON), two models, three trials per task: 240 requests. Gemini 3.1 Flash-Lite and 3.5 Flash-Lite are configurable candidates; verify both are free and available in your project before running. Execution is sequential and shuffled using a fixed seed. Temperature is 0.2; generation is capped at 512 tokens. A seed fixes request order, not model outputs.

## Setup

Python 3.11+; from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
pytest -q
```

For live evaluation, create a key in a **Free Tier** Google AI Studio project at https://aistudio.google.com/api-keys and verify billing and rate limits in AI Studio. Do not enable billing. Never enter keys into source files, GitHub, or chat. On macOS (default zsh):

```zsh
read -s 'GEMINI_API_KEY?Gemini API key: '
export GEMINI_API_KEY
llm-eval run --config config.yaml --confirm-free-plan
llm-eval report --results results/live
unset GEMINI_API_KEY
```

The confirmation flag is a manual attestation, not an independent billing-plan check. Do not use a paid account. The client uses only the Gemini Developer REST API, checks model availability, spaces requests by at least fifteen seconds by default, stops on authorization/quota errors, and does not automatically retry. If rate-limited, check the reset time and rerun the same command to resume. Do not run concurrent processes against the same results directory. Live results are ignored by Git until deliberately reviewed and copied to a publishable example directory.

## Outputs

- `manifest.json`: experiment configuration, expected trial grid and dataset SHA-256.
- `responses.jsonl`: one row per trial, response, correctness, request status, elapsed seconds, returned model and token usage when available.
- `summary.csv`: aggregate model metrics.
- `paired_accuracy.json`: paired bootstrap difference and interval.
- `report.md` and four PNG charts (latency omitted if no successful requests).

## Methodology

Accuracy = correct trials / scheduled trials; unsuccessful requests and truncated completions count as incorrect. Reliability = successful API responses / scheduled trials. Valid response rate measures parseable/nonempty responses of the requested type, not semantic correctness. Consistency = share of tasks whose repeated successful, valid normalized answers all agree, including consistently wrong answers. Text matching ignores casing and whitespace; numbers use exact decimal equivalence; JSON uses canonical serialization and rejects duplicate keys/nonfinite constants. Strict scoring can penalize otherwise useful prose or equivalent alternative formats. Latency is end-to-end client request time, summarized on successful requests; it is not pure model inference speed.

The paired bootstrap resamples the 40 task-level differences in mean correctness (10,000 draws, fixed seed). It does not treat the 240 calls as independent questions. Its interval is exploratory and does not establish population-level superiority; the dataset is small, purposive and may have ceiling effects. The model size and provider setting are not independently controlled causal variables. Costs remain null until independently verified; token counts are retained. Free-tier execution is not an estimate of commercial inference cost.

## Tests

Offline tests exercise scoring, the trial schedule, metrics, reporting and incomplete-result rejection. Test fixtures are explicitly artificial and must never be presented as live model performance. GitHub Actions runs offline tests without credentials.

## Portfolio description

A Python toolkit for reproducible LLM benchmarking, combining randomized repeated evaluations, deterministic scoring, paired statistical analysis and automated comparison reports. Designed to assess model accuracy, consistency, response reliability and latency on a standardized synthetic task set.

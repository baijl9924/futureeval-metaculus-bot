# futureeval-metaculus-bot

Open-source MIT multi-domain AI forecasting engine for Metaculus bot tournaments: MiniBench (`minibench`, project ID `33228`), FutureEval (`fall-futureeval-2026` and upcoming `spring-2027`), and Animal Futures (`33016`).

Core runtime depends only on Python 3.10+ stdlib and `numpy`.

## Live tournament snapshot (2026-12-26)

Verified directly against public Metaculus API v2 read endpoints (`python -m futureeval scan`):

| Tournament | Project ID / Slug | Prize Pool | Forecasters | Open Posts | Forecastable Questions | Breakdown |
| --- | --- | --- | --- | --- | --- | --- |
| Animal Futures Tournament | `33016` | $3,400 | 419 | 19 | 18 | 4 binary, 2 multiple_choice, 9 numeric, 3 discrete |
| MiniBench | `33228` / `minibench` | $1,000 every 2 weeks | 843 | 0 (between cycles) | 0 | Last batch closed 2026-12-16; see `data/live_scan_minibench.json` |
| Fall 2026 FutureEval | `33121` / `fall-futureeval-2026` | $50,000 | active | check live | check live | Spring 2027 opens 2027-01-25 (`--tournament spring-2027` auto-resolves slug once published) |

Unauthenticated Metaculus API calls run under the Restricted tier, which returns `null` for `resolution` and `aggregations` on public reads. Live submission and `my_forecasts` idempotency checks require `METACULUS_TOKEN`.

## Architecture

- `src/futureeval/metaculus_client.py` handles Metaculus API v2 tournament aliases, polite rate throttling, `Retry-After` backoff on HTTP 429/5xx, pagination guards against empty `results` with non-null `next`, idempotent active-forecast checks (`my_forecasts.latest.end_time is None`), exact submission payloads (`probability_yes`, `probability_yes_per_category`, `continuous_cdf`), and mandatory rationale comments (`>= 120` chars, private by default).
- `src/futureeval/cdf.py` builds and validates continuous and discrete CDFs across linear and log-scaled (`zero_point != None`) axes, using API-provided `scaling.continuous_range` verbatim when present. Enforces Metaculus length (`201` for numeric/date, `inbound_outcome_count + 1` for discrete), open/closed endpoint rules (`>= 0.001` / `0.0` lower, `<= 0.999` / `1.0` upper), minimum step `>= 5e-5`, and maximum step `<= min(0.59, 0.2 * 200 / inbound_outcome_count)`.
- `src/futureeval/research.py` builds timestamped, deduplicated evidence dossiers with optional publication-date cutoff filtering. Zero-cost adapters cover Wikipedia REST search, Hacker News Algolia, arXiv Atom, and DuckDuckGo Instant Answer. Optional keyed adapters auto-enable when `TAVILY_API_KEY`, `EXA_API_KEY`, `SERPER_API_KEY`, `PERPLEXITY_API_KEY`, or `ASKNEWS_API_KEY` is set.
- `src/futureeval/forecaster.py` supports any OpenAI-compatible endpoint (`OPENAI_API_KEY` or `LLM_API_KEY`, `OPENAI_BASE_URL`, `LLM_MODELS`) plus native Anthropic Messages (`ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`). Each question runs a 3-persona protocol (Outside-View Base-Rate Analyst, Inside-View Evidence Synthesizer, Adversarial Red-Team and Calibration Auditor) with strict JSON parsing and automatic repair retry. Without an LLM key, dry-runs fall back to `OfflineBaselineForecaster` for schema verification only; `--live` refuses to submit baseline priors.
- `src/futureeval/aggregation.py` implements trimmed weighted logit pooling with Neyman-style extremization and `[0.005, 0.995]` clamping, geometric-mean multiple-choice pooling with Dirichlet smoothing and exact sum-to-1 normalization, linear CDF opinion pooling, and Brier/log/ECE/peer-delta metrics.
- `src/futureeval/backtest.py` evaluates pooling and out-of-fold extremization on real resolved binary questions in `data/forecastbench_2024_07_21_resolved.json` (CC-BY-SA-4.0, attributed in `data/DATA_LICENSE.md`).
- `src/futureeval/cli.py` exposes `scan`, `backtest`, and `run` (defaults to `--dry-run`).

## Quickstart

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest -v

# Live read-only scans (no API token required)
python3 -m futureeval scan --tournament 33016
python3 -m futureeval scan --tournament minibench --include-recent 10

# Reproducible offline calibration benchmark
python3 -m futureeval backtest --out data/backtest_report.json

# Safe dry-run validating all live payloads and CDFs
python3 -m futureeval run --tournament 33016 --dry-run --no-research --force-baseline --out runs/dryrun_33016.json
```

See [ACTIVATION_GUIDE.md](ACTIVATION_GUIDE.md) for 60-second live setup and GitHub Actions scheduling.

## Reproducible calibration benchmark

Evaluated on 57 real resolved prediction-market binary questions from ForecastBench `2024-07-21` `human_super_individual` panels (`infer`: 10, `manifold`: 16, `metaculus`: 9, `polymarket`: 22; positive rate `0.2632`), with 5-fold out-of-fold tuning of extremization factor `d` (`trim_frac = 0.1`, clamped `[0.005, 0.995]`, per-fold selected `d = [0.8, 0.8, 0.8, 0.8, 1.0]`, median `0.8`):

| Method (n=57) | Brier | Log Score | ECE (10-bin) | Peer Log Delta vs Median |
| --- | --- | --- | --- | --- |
| naive_prior_50pct | 0.25000 | -0.69315 | 0.23684 | -0.43090 |
| single_forecaster_avg_raw | 0.09555 | -0.31805 | n/a | n/a |
| crowd_median_clamped | 0.08303 | -0.26337 | 0.10544 | -0.00113 |
| linear_mean_pool | 0.08439 | -0.26067 | 0.12020 | +0.00158 |
| trimmed_logit_d1 | 0.08473 | -0.27027 | 0.10364 | -0.00803 |
| trimmed_logit_oof_extremized | 0.08303 | -0.27390 | 0.12106 | -0.01165 |

On the Metaculus-only subset (`n=9`): `naive_prior` scores Brier `0.25000` / Log `-0.69315` / ECE `0.16667`; `linear_mean_pool` scores Brier `0.03866` / Log `-0.14141` / PeerDelta `-0.00367`; `trimmed_logit_d1` scores Brier `0.03584` / Log `-0.12577` / ECE `0.09807` / PeerDelta `+0.01197`; `trimmed_logit_oof_extremized` scores Brier `0.03651` / Log `-0.13530` / PeerDelta `+0.00244`.

Note on results: individual superforecaster panels are already sharp, so clamping raw predictions to `[0.005, 0.995]` lifts average individual log score from `-0.31805` to `-0.30834`, and OOF tuning picks `d = 0.8` rather than pushing logits further out. No synthetic LLM scores are included. Re-run `python3 -m futureeval backtest` to reproduce every number from `data/forecastbench_2024_07_21_resolved.json`.

## License

Source code is licensed under MIT (`LICENSE`). The bundled ForecastBench benchmark snapshot is licensed under CC-BY-SA-4.0 (`data/DATA_LICENSE.md`).

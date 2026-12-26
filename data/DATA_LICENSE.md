# Data Attribution and Licensing

The repository source code is licensed under MIT (`../LICENSE`).

`data/forecastbench_2024_07_21_resolved.json` is a derived subset of the
ForecastBench datasets published by the Forecasting Research Institute under
CC-BY-SA-4.0:

- Upstream repository: https://github.com/forecastingresearch/forecastbench-datasets
- License: Creative Commons Attribution Share Alike 4.0 International (CC-BY-SA-4.0)
- Source files: `datasets/forecast_sets/2024-07-21/2024-07-21.ForecastBench.human_super_individual.json`, `datasets/resolution_sets/2024-07-21_resolution_set.json`, and `datasets/question_sets/2024-07-21-human.json`
- Modifications: filtered to resolved binary prediction-market questions (`infer`, `manifold`, `metaculus`, `polymarket`) with at least 5 unique forecasters, deduplicated to the latest forecast per `user_id`, and stripped raw search logs to keep the snapshot compact.

Any redistribution or derivative work built from `data/forecastbench_2024_07_21_resolved.json` remains subject to CC-BY-SA-4.0.

`data/live_scan_33016.json` and `data/live_scan_minibench.json` contain metadata snapshots fetched from public Metaculus API v2 read endpoints on 2026-12-26 for reproducibility and schema verification.

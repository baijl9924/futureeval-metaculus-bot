"""Reproducible offline calibration and pooling benchmark on real resolved questions."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from futureeval.aggregation import (
    brier_score,
    expected_calibration_error,
    log_score,
    peer_log_delta,
    trimmed_logit_pool,
)

DEFAULT_SNAPSHOT_PATH = Path(__file__).resolve().parents[2] / "data" / "forecastbench_2024_07_21_resolved.json"
DEFAULT_D_GRID: tuple[float, ...] = tuple(round(0.6 + 0.1 * i, 2) for i in range(15))  # 0.6..2.0


def load_resolved_snapshot(path: str | Path = DEFAULT_SNAPSHOT_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _evaluate_predictions(
    preds: list[float],
    outcomes: list[float],
    crowd_median: list[float],
) -> dict[str, float]:
    return {
        "brier": round(brier_score(preds, outcomes), 5),
        "log_score": round(log_score(preds, outcomes), 5),
        "ece_10": round(expected_calibration_error(preds, outcomes, n_bins=10), 5),
        "peer_log_delta_vs_median": round(peer_log_delta(preds, crowd_median, outcomes), 5),
    }


def _tune_extremize_d(
    forecast_lists: list[list[float]],
    outcomes: list[float],
    *,
    trim_frac: float = 0.1,
    d_grid: tuple[float, ...] = DEFAULT_D_GRID,
) -> float:
    best_d = 1.0
    best_score = -math.inf
    for d in d_grid:
        preds = [
            trimmed_logit_pool(fs, trim_frac=trim_frac, extremize_d=d, clamp=(0.005, 0.995))
            for fs in forecast_lists
        ]
        score = log_score(preds, outcomes)
        if score > best_score:
            best_score = score
            best_d = d
    return best_d


def run_benchmark(
    snapshot_path: str | Path = DEFAULT_SNAPSHOT_PATH,
    *,
    n_folds: int = 5,
    trim_frac: float = 0.1,
    d_grid: tuple[float, ...] = DEFAULT_D_GRID,
) -> dict[str, Any]:
    """Run honest out-of-fold calibration benchmark on real resolved ForecastBench questions."""
    data = load_resolved_snapshot(snapshot_path)
    questions = list(data.get("questions") or [])
    if len(questions) < n_folds:
        raise ValueError(f"Need at least {n_folds} questions for {n_folds}-fold CV")

    outcomes = [float(q["resolved_to"]) for q in questions]
    f_lists = [[float(x) for x in q["forecasts"]] for q in questions]
    crowd_median = [float(np.median(fs)) for fs in f_lists]
    mean_pool = [min(max(float(np.mean(fs)), 0.005), 0.995) for fs in f_lists]
    logit_d1 = [
        trimmed_logit_pool(fs, trim_frac=trim_frac, extremize_d=1.0, clamp=(0.005, 0.995))
        for fs in f_lists
    ]
    naive = [0.5] * len(questions)

    # Expected score of picking a single individual forecaster at random from each question
    indiv_brier = float(
        np.mean([float(np.mean([(p - y) ** 2 for p in fs])) for fs, y in zip(f_lists, outcomes)])
    )
    indiv_log = float(
        np.mean([log_score(fs, [y] * len(fs), eps=1e-6) for fs, y in zip(f_lists, outcomes)])
    )
    indiv_log_clamped = float(
        np.mean(
            [
                log_score([min(max(p, 0.005), 0.995) for p in fs], [y] * len(fs), eps=1e-6)
                for fs, y in zip(f_lists, outcomes)
            ]
        )
    )

    # Out-of-fold Neyman extremization tuning (zero leakage into held-out fold)
    oof_preds = [0.0] * len(questions)
    fold_ds: list[float] = []
    # Deterministic interleaved assignment balanced across sources (sorted by source, id)
    indices = list(range(len(questions)))
    for fold in range(n_folds):
        val_idx = [i for i in indices if i % n_folds == fold]
        train_idx = [i for i in indices if i % n_folds != fold]
        d_star = _tune_extremize_d(
            [f_lists[i] for i in train_idx],
            [outcomes[i] for i in train_idx],
            trim_frac=trim_frac,
            d_grid=d_grid,
        )
        fold_ds.append(d_star)
        for i in val_idx:
            oof_preds[i] = trimmed_logit_pool(
                f_lists[i], trim_frac=trim_frac, extremize_d=d_star, clamp=(0.005, 0.995)
            )

    # Metaculus-only subset metrics (reported transparently alongside full market subset)
    mc_idx = [i for i, q in enumerate(questions) if q.get("source") == "metaculus"]
    metaculus_subset: dict[str, Any] = {"n": len(mc_idx)}
    if mc_idx:
        mc_y = [outcomes[i] for i in mc_idx]
        mc_med = [crowd_median[i] for i in mc_idx]
        metaculus_subset["naive_prior"] = _evaluate_predictions([naive[i] for i in mc_idx], mc_y, mc_med)
        metaculus_subset["linear_mean_pool"] = _evaluate_predictions([mean_pool[i] for i in mc_idx], mc_y, mc_med)
        metaculus_subset["trimmed_logit_d1"] = _evaluate_predictions([logit_d1[i] for i in mc_idx], mc_y, mc_med)
        metaculus_subset["trimmed_logit_oof_extremized"] = _evaluate_predictions(
            [oof_preds[i] for i in mc_idx], mc_y, mc_med
        )

    return {
        "dataset": data.get("dataset"),
        "license": data.get("license"),
        "attribution": data.get("attribution"),
        "question_count": len(questions),
        "positive_rate": round(float(np.mean(outcomes)), 4),
        "by_source": data.get("by_source"),
        "trim_frac": trim_frac,
        "n_folds": n_folds,
        "oof_selected_d_per_fold": fold_ds,
        "recommended_extremize_d": round(float(np.median(fold_ds)), 2),
        "metrics": {
            "naive_prior_50pct": _evaluate_predictions(naive, outcomes, crowd_median),
            "single_forecaster_avg_raw": {
                "brier": round(indiv_brier, 5),
                "log_score": round(indiv_log, 5),
                "log_score_clamped_005_995": round(indiv_log_clamped, 5),
            },
            "crowd_median_clamped": _evaluate_predictions(
                [min(max(p, 0.005), 0.995) for p in crowd_median], outcomes, crowd_median
            ),
            "linear_mean_pool": _evaluate_predictions(mean_pool, outcomes, crowd_median),
            "trimmed_logit_d1": _evaluate_predictions(logit_d1, outcomes, crowd_median),
            "trimmed_logit_oof_extremized": _evaluate_predictions(oof_preds, outcomes, crowd_median),
        },
        "metaculus_only_subset": metaculus_subset,
        "note": (
            "Evaluated on real ForecastBench 2024-07-21 individual human superforecaster panels "
            "with zero fabricated LLM numbers. Unauthenticated Metaculus API calls return null "
            "resolution/aggregation fields under Metaculus Restricted tier, so ForecastBench "
            "(CC-BY-SA-4.0) supplies reproducible ground-truth outcomes and individual predictions."
        ),
    }

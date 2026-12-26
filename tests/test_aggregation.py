from __future__ import annotations

import pytest

from futureeval.aggregation import (
    brier_score,
    expected_calibration_error,
    log_score,
    peer_log_delta,
    pool_cdfs,
    pool_multiple_choice,
    trimmed_logit_pool,
)
from futureeval.cdf import QuestionScaling, cdf_from_quantiles, validate_metaculus_cdf


def test_trimmed_logit_pool_removes_outliers_and_extremizes() -> None:
    probs = [0.001, 0.60, 0.65, 0.70, 0.999]
    untrimmed = trimmed_logit_pool(probs, trim_frac=0.0, extremize_d=1.0)
    trimmed = trimmed_logit_pool(probs, trim_frac=0.2, extremize_d=1.0)
    ext = trimmed_logit_pool(probs, trim_frac=0.2, extremize_d=1.5)
    assert 0.60 < trimmed < 0.70
    assert abs(trimmed - 0.65) <= abs(untrimmed - 0.65) + 0.05
    assert ext > trimmed


def test_trimmed_logit_pool_clamps_extreme_values() -> None:
    assert trimmed_logit_pool([1.0, 1.0], extremize_d=2.0) == pytest.approx(0.995)
    assert trimmed_logit_pool([0.0, 0.0], extremize_d=2.0) == pytest.approx(0.005)


def test_pool_multiple_choice_sums_to_one_exact() -> None:
    opts = ["A", "B", "C", "D"]
    dists = [
        {"A": 0.70, "B": 0.20, "C": 0.08, "D": 0.02},
        {"A": 0.50, "B": 0.30, "C": 0.15, "D": 0.05},
        {"A": 0.60, "B": 0.25, "C": 0.10, "D": 0.05},
    ]
    pooled = pool_multiple_choice(dists, opts, dirichlet_alpha=0.03, extremize_d=1.1)
    assert sum(pooled.values()) == pytest.approx(1.0, abs=1e-6)
    assert all(0.001 <= v <= 0.999 for v in pooled.values())
    assert pooled["A"] > pooled["B"] > pooled["C"] > pooled["D"]


def test_pool_cdfs_produces_valid_cdf() -> None:
    sc = QuestionScaling(0.0, 100.0, True, True, 201)
    c1 = cdf_from_quantiles({0.1: 10, 0.5: 30, 0.9: 60}, sc)
    c2 = cdf_from_quantiles({0.1: 20, 0.5: 50, 0.9: 80}, sc)
    pooled = pool_cdfs([c1, c2], sc)
    validate_metaculus_cdf(pooled, sc)


def test_scoring_metrics_invariants() -> None:
    preds = [0.8, 0.2, 0.9, 0.1]
    outcomes = [1.0, 0.0, 1.0, 0.0]
    assert brier_score(preds, outcomes) == pytest.approx(0.025)
    assert log_score(preds, outcomes) > log_score([0.5, 0.5, 0.5, 0.5], outcomes)
    assert expected_calibration_error([0.5, 0.5], [0.0, 1.0]) == pytest.approx(0.0)
    assert peer_log_delta(preds, [0.5] * 4, outcomes) > 0.0

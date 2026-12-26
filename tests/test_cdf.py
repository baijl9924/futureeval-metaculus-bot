from __future__ import annotations

import numpy as np
import pytest

from futureeval.cdf import (
    MIN_CDF_STEP,
    QuestionScaling,
    cdf_from_quantiles,
    cdf_quantiles,
    format_axis_value,
    max_pmf_step,
    standardize_cdf,
    validate_metaculus_cdf,
)


def _numeric_scaling(open_lo: bool = True, open_hi: bool = True, zero_point: float | None = None) -> QuestionScaling:
    return QuestionScaling(
        range_min=1.0 if zero_point is not None else 0.0,
        range_max=100.0,
        open_lower_bound=open_lo,
        open_upper_bound=open_hi,
        cdf_size=201,
        zero_point=zero_point,
    )


@pytest.mark.parametrize("open_lo,open_hi", [(True, True), (True, False), (False, True), (False, False)])
def test_standardize_all_bound_combinations(open_lo: bool, open_hi: bool) -> None:
    sc = _numeric_scaling(open_lo, open_hi)
    q_map = {0.05: 10, 0.1: 15, 0.25: 25, 0.5: 40, 0.75: 55, 0.9: 75, 0.95: 85}
    cdf = cdf_from_quantiles(q_map, sc)
    validate_metaculus_cdf(cdf, sc)
    assert len(cdf) == 201
    steps = np.diff(cdf)
    assert float(steps.min()) >= MIN_CDF_STEP - 1e-12
    assert float(steps.max()) <= max_pmf_step(201, include_wiggle_room=False) + 1e-9
    qs = cdf_quantiles(cdf, sc, probs=(0.5,))
    assert 35.0 <= qs[0.5] <= 45.0


def test_log_scaled_zero_point_axis() -> None:
    sc = _numeric_scaling(open_lo=True, open_hi=True, zero_point=0.0)
    axis = sc.x_axis()
    assert axis[0] == pytest.approx(1.0)
    assert axis[-1] == pytest.approx(100.0)
    # Log-scaled midpoint is geometric mean (10), much less than arithmetic mean (50.5)
    assert axis[100] == pytest.approx(10.0, rel=1e-3)
    cdf = cdf_from_quantiles({0.1: 3.0, 0.25: 6.0, 0.5: 10.0, 0.75: 20.0, 0.9: 40.0}, sc)
    validate_metaculus_cdf(cdf, sc)


def test_discrete_scaling_and_exact_continuous_range() -> None:
    # Matches real Animal Futures post 43277 fractional discrete grid (inbound=86, cr=87)
    cr = np.linspace(3.5603715185, 30.1857584965, 87).tolist()
    raw_q = {
        "type": "discrete",
        "open_lower_bound": False,
        "open_upper_bound": True,
        "inbound_outcome_count": 86,
        "scaling": {
            "range_min": 3.5603715185,
            "range_max": 30.1857584965,
            "zero_point": None,
            "open_lower_bound": False,
            "open_upper_bound": True,
            "inbound_outcome_count": 86,
            "continuous_range": cr,
        },
    }
    sc = QuestionScaling.from_question(raw_q)
    assert sc.cdf_size == 87
    assert np.allclose(sc.x_axis(), cr)
    cdf = cdf_from_quantiles({0.1: 6.0, 0.5: 12.0, 0.9: 22.0}, sc)
    validate_metaculus_cdf(cdf, sc)
    assert cdf[0] == 0.0
    assert cdf[-1] <= 0.999


@pytest.mark.parametrize("inbound", [5, 21, 51, 200])
def test_discrete_lengths_and_max_step_cap(inbound: int) -> None:
    raw = np.zeros(inbound + 1)
    raw[inbound // 2 :] = 1.0  # Dirac spike
    cdf = standardize_cdf(raw, open_lower_bound=True, open_upper_bound=True)
    sc = QuestionScaling(0.0, float(inbound), True, True, inbound + 1)
    validate_metaculus_cdf(cdf, sc)
    assert float(np.diff(cdf).max()) <= 0.59 + 1e-9
    assert float(np.diff(cdf).min()) >= MIN_CDF_STEP - 1e-12


def test_dirac_spike_standardization_preserves_min_and_max_steps() -> None:
    raw = np.zeros(201)
    raw[100:] = 1.0
    cdf = standardize_cdf(raw, open_lower_bound=False, open_upper_bound=True)
    sc = _numeric_scaling(open_lo=False, open_hi=True)
    validate_metaculus_cdf(cdf, sc)
    assert cdf[0] == 0.0
    assert cdf[-1] <= 0.999


def test_format_axis_value() -> None:
    sc = QuestionScaling(0, 100, True, True, 201, is_date=True)
    assert format_axis_value(1735689600.0, sc) == "2025-01-01"
    sc_num = QuestionScaling(0, 10, True, True, 201)
    assert format_axis_value(8.5e9, sc_num, "USD") == "8.50B USD"
    assert format_axis_value(42.3, sc_num, "%") == "42.3%"

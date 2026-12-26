"""Metaculus-compliant continuous and discrete CDF builder and validator.

Handles linear and log-scaled (`zero_point != None`) axes, exact API-provided
`continuous_range` grids (including fractional discrete axes), open/closed
bounds, smooth Fritsch-Carlson monotone cubic quantile interpolation, and
strict step-size bounds:
- CDF length: 201 for standard numeric/date questions (`inbound_outcome_count = 200`),
  or `inbound_outcome_count + 1` for discrete questions.
- Open lower bound: `cdf[0] >= 0.001`; closed lower bound: `cdf[0] == 0.0`.
- Open upper bound: `cdf[-1] <= 0.999`; closed upper bound: `cdf[-1] == 1.0`.
- Minimum adjacent step: `>= 5e-5`.
- Maximum adjacent step: `<= min(0.59, 0.2 * (200 / inbound_outcome_count))`
  (falling back to 1.0 only in the degenerate `inbound_outcome_count == 1` case).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

DEFAULT_CDF_SIZE = 201
DEFAULT_INBOUND_OUTCOME_COUNT = 200
MAX_NUMERIC_PMF_VALUE = 0.2
ABSOLUTE_MAX_STEP = 0.59
MIN_CDF_STEP = 5e-5


def max_pmf_step(cdf_size: int, include_wiggle_room: bool = True) -> float:
    """Maximum allowed single-step probability mass matching Metaculus validation."""
    inbound = cdf_size - 1
    if inbound <= 1:
        return 1.0
    scaled = MAX_NUMERIC_PMF_VALUE * (DEFAULT_INBOUND_OUTCOME_COUNT / inbound)
    cap = min(ABSOLUTE_MAX_STEP, scaled)
    return cap * 0.95 if include_wiggle_room else cap


@dataclass(frozen=True)
class QuestionScaling:
    """Parsed Metaculus question scaling metadata."""

    range_min: float
    range_max: float
    open_lower_bound: bool
    open_upper_bound: bool
    cdf_size: int
    zero_point: float | None = None
    is_date: bool = False
    is_discrete: bool = False
    continuous_range: tuple[float, ...] | None = None

    @classmethod
    def from_question(cls, question: dict[str, Any]) -> "QuestionScaling":
        sc = question.get("scaling") or {}
        qtype = str(question.get("type") or "numeric")
        range_min = float(sc["range_min"])
        range_max = float(sc["range_max"])
        raw_cr = sc.get("continuous_range")
        inbound = sc.get("inbound_outcome_count")
        if inbound is None:
            inbound = question.get("inbound_outcome_count")
        if inbound is None:
            inbound = (len(raw_cr) - 1) if raw_cr else DEFAULT_INBOUND_OUTCOME_COUNT
        cdf_size = int(inbound) + 1

        cr_tuple: tuple[float, ...] | None = None
        if isinstance(raw_cr, list) and len(raw_cr) == cdf_size:
            vals = [float(v) for v in raw_cr]
            if all(np.isfinite(v) for v in vals) and all(
                vals[i + 1] > vals[i] for i in range(len(vals) - 1)
            ):
                cr_tuple = tuple(vals)

        zero_raw = sc.get("zero_point")
        zero_point = float(zero_raw) if zero_raw is not None else None
        open_lower = bool(sc.get("open_lower_bound", question.get("open_lower_bound", False)))
        open_upper = bool(sc.get("open_upper_bound", question.get("open_upper_bound", False)))
        return cls(
            range_min=range_min,
            range_max=range_max,
            open_lower_bound=open_lower,
            open_upper_bound=open_upper,
            cdf_size=cdf_size,
            zero_point=zero_point,
            is_date=(qtype == "date"),
            is_discrete=(qtype == "discrete"),
            continuous_range=cr_tuple,
        )

    def x_axis(self) -> np.ndarray:
        """Nominal x-axis values at each CDF grid point."""
        if self.continuous_range is not None and len(self.continuous_range) == self.cdf_size:
            return np.asarray(self.continuous_range, dtype=float)
        locs = np.linspace(0.0, 1.0, self.cdf_size)
        if self.zero_point is None:
            return self.range_min + (self.range_max - self.range_min) * locs
        deriv_ratio = (self.range_max - self.zero_point) / (self.range_min - self.zero_point)
        return self.range_min + (self.range_max - self.range_min) * (
            (deriv_ratio ** locs) - 1.0
        ) / (deriv_ratio - 1.0)


def _fritsch_carlson_interp(
    xs: np.ndarray,
    ys: np.ndarray,
    eval_x: np.ndarray,
) -> np.ndarray:
    """Monotone piecewise cubic Hermite interpolation (Fritsch-Carlson)."""
    n = xs.size
    if n == 1:
        return np.full_like(eval_x, ys[0], dtype=float)
    if n == 2:
        return np.interp(eval_x, xs, ys)

    h = np.diff(xs)
    delta = np.diff(ys) / h

    m = np.zeros(n, dtype=float)
    m[0] = delta[0]
    m[-1] = delta[-1]
    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] <= 0.0:
            m[i] = 0.0
        else:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])

    # Enforce monotonicity circle condition
    for i in range(n - 1):
        if abs(delta[i]) <= 1e-15:
            m[i] = 0.0
            m[i + 1] = 0.0
            continue
        alpha = m[i] / delta[i]
        beta = m[i + 1] / delta[i]
        norm = alpha * alpha + beta * beta
        if norm > 9.0:
            tau = 3.0 / np.sqrt(norm)
            m[i] = tau * alpha * delta[i]
            m[i + 1] = tau * beta * delta[i]

    out = np.empty_like(eval_x, dtype=float)
    idx = np.searchsorted(xs, eval_x, side="right") - 1
    idx = np.clip(idx, 0, n - 2)
    for k, x in enumerate(eval_x):
        if x <= xs[0]:
            out[k] = ys[0]
        elif x >= xs[-1]:
            out[k] = ys[-1]
        else:
            i = int(idx[k])
            t = (x - xs[i]) / h[i]
            t2 = t * t
            t3 = t2 * t
            h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            h10 = t3 - 2.0 * t2 + t
            h01 = -2.0 * t3 + 3.0 * t2
            h11 = t3 - t2
            out[k] = h00 * ys[i] + h10 * h[i] * m[i] + h01 * ys[i + 1] + h11 * h[i] * m[i + 1]
    return np.maximum.accumulate(np.clip(out, 0.0, 1.0))


def standardize_cdf(
    raw_cdf: list[float] | np.ndarray,
    open_lower_bound: bool,
    open_upper_bound: bool,
) -> list[float]:
    """Standardize a non-decreasing CDF to obey every Metaculus API constraint."""
    arr = np.asarray(raw_cdf, dtype=float).copy()
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("raw_cdf must be a 1-D array with at least 2 points")
    if not np.all(np.isfinite(arr)):
        raise ValueError("raw_cdf contains non-finite values")
    arr = np.maximum.accumulate(np.clip(arr, 0.0, 1.0))

    scale_lower = 0.0 if open_lower_bound else float(arr[0])
    scale_upper = 1.0 if open_upper_bound else float(arr[-1])
    inbound_mass = scale_upper - scale_lower
    if inbound_mass <= 1e-12:
        arr = np.linspace(0.0, 1.0, arr.size)
        scale_lower = 0.0
        scale_upper = 1.0
        inbound_mass = 1.0

    locs = np.linspace(0.0, 1.0, arr.size)
    rescaled = (arr - scale_lower) / inbound_mass

    # Reserve at least 0.0102 uniform floor across the inbound range so steps >= 5.1e-5
    # even on 200-bin numeric questions, plus 0.001 mass outside open bounds.
    uniform_floor = 0.0102
    lower_tail = 0.001 if open_lower_bound else 0.0
    upper_tail = 0.001 if open_upper_bound else 0.0
    span = 1.0 - lower_tail - upper_tail
    signal_weight = span - uniform_floor
    cdf = signal_weight * rescaled + uniform_floor * locs + lower_tail
    cdf = np.maximum.accumulate(cdf)
    if not open_lower_bound:
        cdf[0] = 0.0
    if not open_upper_bound:
        cdf[-1] = 1.0

    # Enforce both min_step and max_step simultaneously in PMF space via bisection.
    pmf = np.diff(cdf, prepend=0.0, append=1.0)
    inbound_n = arr.size - 1
    target_inbound = float(cdf[-1] - cdf[0])
    cap = max_pmf_step(arr.size, include_wiggle_room=True)
    if cap * inbound_n < target_inbound:
        cap = max_pmf_step(arr.size, include_wiggle_room=False)
    min_step = min(MIN_CDF_STEP * 1.02, target_inbound / (inbound_n * 1.01))

    def _clip_inner(scale: float) -> np.ndarray:
        return np.clip(scale * pmf[1:-1], min_step, cap)

    lo = 0.0
    hi = 1.0
    for _ in range(100):
        if float(_clip_inner(hi).sum()) >= target_inbound:
            break
        hi *= 1.5
    else:
        pmf[1:-1] = target_inbound / inbound_n
        out_cdf = np.round(np.cumsum(pmf)[:-1], 10)
        if not open_lower_bound:
            out_cdf[0] = 0.0
        if not open_upper_bound:
            out_cdf[-1] = 1.0
        return [float(v) for v in out_cdf]

    scale = 1.0
    for _ in range(100):
        scale = 0.5 * (lo + hi)
        s = float(_clip_inner(scale).sum())
        if s < target_inbound:
            lo = scale
        else:
            hi = scale
        if abs(s - target_inbound) < 1e-12 or (hi - lo) < 1e-9:
            break

    pmf[1:-1] = _clip_inner(scale)
    residual = target_inbound - float(pmf[1:-1].sum())
    if abs(residual) > 0.0:
        # Spread tiny rounding residual only onto bins with room
        slack = (cap - pmf[1:-1]) if residual > 0 else (pmf[1:-1] - min_step)
        total_slack = float(slack.sum())
        if total_slack > 0:
            pmf[1:-1] += residual * (slack / total_slack)
            pmf[1:-1] = np.clip(pmf[1:-1], min_step, cap)

    out_cdf = np.round(np.cumsum(pmf)[:-1], 10)
    if not open_lower_bound:
        out_cdf[0] = 0.0
    if not open_upper_bound:
        out_cdf[-1] = 1.0
    # Final guard against rounding dipping a step below MIN_CDF_STEP
    for i in range(out_cdf.size - 1):
        if out_cdf[i + 1] - out_cdf[i] < MIN_CDF_STEP:
            out_cdf[i + 1] = round(float(out_cdf[i] + MIN_CDF_STEP), 10)
    if not open_upper_bound and out_cdf[-1] > 1.0:
        out_cdf[-1] = 1.0
    return [float(v) for v in out_cdf]


def cdf_from_quantiles(
    quantiles: dict[float, float],
    scaling: QuestionScaling,
) -> list[float]:
    """Convert percentile estimates {prob: value} into a validated Metaculus CDF.

    Accepts probabilities in (0, 1) (e.g. {0.1: 12, 0.25: 15, 0.5: 18, 0.75: 22, 0.9: 27}).
    Smoothly extrapolates tails in axis-index space so open bounds retain realistic tail mass.
    """
    if len(quantiles) < 2:
        raise ValueError("Need at least 2 quantile points to construct a CDF")

    pairs = sorted((float(p), float(v)) for p, v in quantiles.items())
    ps = np.asarray([p for p, _ in pairs], dtype=float)
    vs = np.asarray([v for _, v in pairs], dtype=float)
    if not (np.all(np.isfinite(ps)) and np.all(np.isfinite(vs))):
        raise ValueError("Quantile probabilities and values must be finite")
    if np.any((ps <= 0.0) | (ps >= 1.0)):
        raise ValueError("Quantile probabilities must lie strictly in (0, 1)")
    # Enforce strictly increasing quantile values by gentle nudging on ties
    span = max(abs(scaling.range_max - scaling.range_min), 1.0)
    eps = span * 1e-6
    for i in range(1, vs.size):
        if vs[i] <= vs[i - 1]:
            vs[i] = vs[i - 1] + eps
    if np.any(np.diff(ps) <= 0.0):
        raise ValueError("Quantile probabilities must be strictly increasing")

    xs = scaling.x_axis()
    # Map quantiles into normalized grid coordinate space [0, 1] so log scaling works seamlessly.
    grid_pos = np.linspace(0.0, 1.0, scaling.cdf_size)
    # Extrapolate anchors linearly outside [range_min, range_max] using outer slope.
    q_grid = np.interp(vs, xs, grid_pos)
    left_slope = (grid_pos[1] - grid_pos[0]) / max(xs[1] - xs[0], 1e-12)
    right_slope = (grid_pos[-1] - grid_pos[-2]) / max(xs[-1] - xs[-2], 1e-12)
    below = vs < xs[0]
    above = vs > xs[-1]
    q_grid[below] = (vs[below] - xs[0]) * left_slope
    q_grid[above] = 1.0 + (vs[above] - xs[-1]) * right_slope

    # Extend knots smoothly beyond endpoints for tail extrapolation
    knot_x = list(q_grid)
    knot_y = list(ps)
    if knot_x[0] > 0.0:
        if scaling.open_lower_bound:
            width = max(q_grid[1] - q_grid[0], 1e-3)
            dp = max(ps[1] - ps[0], 1e-3)
            extrap_p0 = float(np.clip(ps[0] - (knot_x[0] / width) * dp * 0.5, 0.001, ps[0] * 0.9))
            knot_x.insert(0, 0.0)
            knot_y.insert(0, extrap_p0)
        else:
            knot_x.insert(0, 0.0)
            knot_y.insert(0, 0.0)
    if knot_x[-1] < 1.0:
        if scaling.open_upper_bound:
            width = max(q_grid[-1] - q_grid[-2], 1e-3)
            dp = max(ps[-1] - ps[-2], 1e-3)
            extrap_p1 = float(
                np.clip(ps[-1] + ((1.0 - knot_x[-1]) / width) * dp * 0.5, ps[-1] + (1.0 - ps[-1]) * 0.1, 0.999)
            )
            knot_x.append(1.0)
            knot_y.append(extrap_p1)
        else:
            knot_x.append(1.0)
            knot_y.append(1.0)

    # Ensure strictly increasing knot_x (if multiple quantiles fell identically at boundary)
    kx = np.asarray(knot_x, dtype=float)
    ky = np.asarray(knot_y, dtype=float)
    keep = np.concatenate(([True], np.diff(kx) > 1e-9))
    kx = kx[keep]
    ky = ky[keep]
    if kx.size < 2:
        raw = grid_pos.tolist()
    else:
        raw = _fritsch_carlson_interp(kx, ky, grid_pos).tolist()

    cdf = standardize_cdf(raw, scaling.open_lower_bound, scaling.open_upper_bound)
    validate_metaculus_cdf(cdf, scaling)
    return cdf


def validate_metaculus_cdf(cdf: list[float], scaling: QuestionScaling) -> None:
    """Validate that `cdf` obeys every Metaculus API constraint."""
    if len(cdf) != scaling.cdf_size:
        raise ValueError(f"Expected CDF length {scaling.cdf_size}, got {len(cdf)}")
    if any(not (0.0 <= v <= 1.0) or not np.isfinite(v) for v in cdf):
        raise ValueError("CDF values must be finite and within [0, 1]")
    if scaling.open_lower_bound and cdf[0] < 0.001 - 1e-9:
        raise ValueError(f"Open lower bound requires cdf[0] >= 0.001, got {cdf[0]}")
    if not scaling.open_lower_bound and abs(cdf[0]) > 1e-9:
        raise ValueError(f"Closed lower bound requires cdf[0] == 0.0, got {cdf[0]}")
    if scaling.open_upper_bound and cdf[-1] > 0.999 + 1e-9:
        raise ValueError(f"Open upper bound requires cdf[-1] <= 0.999, got {cdf[-1]}")
    if not scaling.open_upper_bound and abs(cdf[-1] - 1.0) > 1e-9:
        raise ValueError(f"Closed upper bound requires cdf[-1] == 1.0, got {cdf[-1]}")

    cap = max_pmf_step(scaling.cdf_size, include_wiggle_room=False) + 1e-9
    for i in range(len(cdf) - 1):
        step = cdf[i + 1] - cdf[i]
        if step < MIN_CDF_STEP - 1e-9:
            raise ValueError(f"Step {i}->{i + 1} too small ({step:.8f} < {MIN_CDF_STEP})")
        if step > cap:
            raise ValueError(f"Step {i}->{i + 1} too large ({step:.8f} > {cap:.8f})")


def cdf_quantiles(
    cdf: list[float],
    scaling: QuestionScaling,
    probs: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
) -> dict[float, float]:
    """Invert a Metaculus CDF back into approximate nominal axis quantiles."""
    xs = scaling.x_axis()
    ys = np.asarray(cdf, dtype=float)
    return {p: float(np.interp(p, ys, xs)) for p in probs}


def format_axis_value(val: float, scaling: QuestionScaling, unit: str = "") -> str:
    """Format numeric, discrete, or Unix-timestamp date axis values cleanly."""
    if scaling.is_date:
        return datetime.fromtimestamp(val, tz=timezone.utc).strftime("%Y-%m-%d")
    u = unit.strip()
    if u == "%":
        return f"{val:.1f}%"
    abs_v = abs(val)
    if abs_v >= 1e9:
        num = f"{val / 1e9:.2f}B"
    elif abs_v >= 1e6:
        num = f"{val / 1e6:.2f}M"
    elif abs_v >= 1e4:
        num = f"{val:,.0f}"
    else:
        num = f"{val:.2f}"
    return f"{num} {u}" if u else num

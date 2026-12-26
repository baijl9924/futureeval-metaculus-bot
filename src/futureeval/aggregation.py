"""Calibration, pooling, extremization, and scoring utilities."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from futureeval.cdf import QuestionScaling, standardize_cdf, validate_metaculus_cdf


def logit(p: float, eps: float = 1e-3) -> float:
    """Safe log-odds transform clamped to [eps, 1 - eps]."""
    clipped = min(max(float(p), eps), 1.0 - eps)
    return math.log(clipped / (1.0 - clipped))


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def trimmed_logit_pool(
    probs: Sequence[float],
    *,
    trim_frac: float = 0.0,
    extremize_d: float = 1.0,
    clamp: tuple[float, float] = (0.005, 0.995),
    input_eps: float = 1e-3,
    weights: Sequence[float] | None = None,
) -> float:
    """Trimmed weighted log-odds pool with Neyman-style extremization and safe clamping."""
    if not probs:
        raise ValueError("probs must be non-empty")
    if not (0.0 <= trim_frac < 0.5):
        raise ValueError(f"trim_frac must be in [0, 0.5), got {trim_frac}")
    if extremize_d <= 0.0:
        raise ValueError(f"extremize_d must be > 0, got {extremize_d}")

    vals = [logit(p, eps=input_eps) for p in probs]
    n = len(vals)
    if weights is not None:
        if len(weights) != n:
            raise ValueError("weights length must match probs length")
        w = [float(x) for x in weights]
        if any(x < 0.0 for x in w) or sum(w) <= 0.0:
            raise ValueError("weights must be non-negative and sum to > 0")
        pairs = sorted(zip(vals, w), key=lambda pair: pair[0])
    else:
        pairs = sorted((v, 1.0) for v in vals)

    k = int(math.floor(n * trim_frac))
    if k > 0 and n - 2 * k >= 1:
        pairs = pairs[k : n - k]

    total_w = sum(w for _, w in pairs)
    pooled_logit = sum(v * w for v, w in pairs) / total_w
    adj = sigmoid(extremize_d * pooled_logit)
    lo, hi = clamp
    return float(min(max(adj, lo), hi))


def pool_multiple_choice(
    distributions: Sequence[dict[str, float]],
    options: Sequence[str],
    *,
    dirichlet_alpha: float = 0.02,
    extremize_d: float = 1.0,
    clamp: tuple[float, float] = (0.001, 0.999),
    weights: Sequence[float] | None = None,
) -> dict[str, float]:
    """Geometric-mean (log) pool for multiple-choice distributions with exact sum-to-1."""
    opts = list(options)
    k = len(opts)
    if k < 2:
        raise ValueError("multiple_choice requires at least 2 options")
    if not distributions:
        raise ValueError("distributions must be non-empty")
    if not (0.0 <= dirichlet_alpha <= 1.0):
        raise ValueError("dirichlet_alpha must be in [0, 1]")

    n = len(distributions)
    if weights is None:
        ws = np.full(n, 1.0 / n, dtype=float)
    else:
        if len(weights) != n:
            raise ValueError("weights length must match distributions length")
        ws = np.asarray(weights, dtype=float)
        if np.any(ws < 0.0) or ws.sum() <= 0.0:
            raise ValueError("weights must be non-negative and sum to > 0")
        ws = ws / ws.sum()

    # Log-linear pool (geometric mean)
    log_scores = np.zeros(k, dtype=float)
    for w, dist in zip(ws, distributions):
        row = np.asarray([max(float(dist.get(opt, 0.0)), 1e-6) for opt in opts], dtype=float)
        row = row / row.sum()
        log_scores += float(w) * np.log(row)

    scaled = extremize_d * (log_scores - float(np.max(log_scores)))
    probs = np.exp(scaled)
    probs = probs / probs.sum()

    # Dirichlet smoothing toward uniform avoids catastrophic zero-mass log loss
    probs = (1.0 - dirichlet_alpha) * probs + dirichlet_alpha / k

    lo, hi = clamp
    if k * lo > 1.0 + 1e-9 or k * hi < 1.0 - 1e-9:
        raise ValueError(f"Incompatible clamp bounds {clamp} for {k} options")

    # Iterative clip-and-renormalize preserving sum == 1.0
    for _ in range(20):
        probs = np.clip(probs, lo, hi)
        s = float(probs.sum())
        if abs(s - 1.0) <= 1e-12:
            break
        if s > 1.0:
            excess = s - 1.0
            room = np.maximum(probs - lo, 0.0)
            if room.sum() > 0:
                probs -= excess * (room / room.sum())
        else:
            deficit = 1.0 - s
            room = np.maximum(hi - probs, 0.0)
            if room.sum() > 0:
                probs += deficit * (room / room.sum())

    rounded = [round(float(p), 6) for p in probs]
    residual = round(1.0 - sum(rounded), 6)
    if residual != 0.0:
        # Adjust the largest option while staying within clamp bounds
        order = sorted(range(k), key=lambda i: rounded[i], reverse=True)
        for idx in order:
            cand = round(rounded[idx] + residual, 6)
            if lo <= cand <= hi:
                rounded[idx] = cand
                break

    out = {opt: val for opt, val in zip(opts, rounded)}
    total = round(sum(out.values()), 6)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Failed to normalize multiple_choice probabilities to 1.0 (got {total})")
    return out


def pool_cdfs(
    cdfs: Sequence[list[float]],
    scaling: QuestionScaling,
    weights: Sequence[float] | None = None,
) -> list[float]:
    """Linear opinion pool over aligned Metaculus CDFs with full re-validation."""
    if not cdfs:
        raise ValueError("cdfs must be non-empty")
    arr = np.asarray(cdfs, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != scaling.cdf_size:
        raise ValueError(f"Each CDF must have length {scaling.cdf_size}")
    if weights is None:
        ws = np.full(arr.shape[0], 1.0 / arr.shape[0], dtype=float)
    else:
        if len(weights) != arr.shape[0]:
            raise ValueError("weights length must match cdfs length")
        ws = np.asarray(weights, dtype=float)
        if np.any(ws < 0.0) or ws.sum() <= 0.0:
            raise ValueError("weights must be non-negative and sum to > 0")
        ws = ws / ws.sum()

    mixed = ws @ arr
    cdf = standardize_cdf(mixed, scaling.open_lower_bound, scaling.open_upper_bound)
    validate_metaculus_cdf(cdf, scaling)
    return cdf


def brier_score(preds: Sequence[float], outcomes: Sequence[float]) -> float:
    """Mean squared error between predicted probabilities and binary outcomes {0, 1}."""
    p = np.asarray(preds, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    return float(np.mean((p - y) ** 2))


def log_score(preds: Sequence[float], outcomes: Sequence[float], eps: float = 1e-6) -> float:
    """Mean natural log score (higher is better; max 0.0)."""
    p = np.clip(np.asarray(preds, dtype=float), eps, 1.0 - eps)
    y = np.asarray(outcomes, dtype=float)
    return float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def expected_calibration_error(
    preds: Sequence[float],
    outcomes: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE) across equal-width probability bins."""
    p = np.asarray(preds, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    n = p.size
    if n == 0:
        return 0.0
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(np.sum(mask))
        if count > 0:
            ece += (count / n) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


def peer_log_delta(
    preds: Sequence[float],
    baseline_preds: Sequence[float],
    outcomes: Sequence[float],
    eps: float = 1e-6,
) -> float:
    """Simulated Peer Score proxy: mean log_score(pred) - log_score(baseline)."""
    return log_score(preds, outcomes, eps=eps) - log_score(baseline_preds, outcomes, eps=eps)

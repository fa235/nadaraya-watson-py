"""Nadaraya-Watson Kernel Estimators.

This module implements four kernel-based weighted-average estimators for 
non-repainting, causal time-series analysis:

- Rational Quadratic kernel
- Gaussian / RBF kernel
- Periodic kernel
- Locally Periodic kernel

Each estimator is causal: at row t it uses x[t], x[t-1], x[t-2], ... only.
The returned value is a weighted average:

    yhat[t] = sum_i source[t-i] * weight[i] / sum_i weight[i]

Causal behavior
---------------
By default, these functions use `window = start_at_bar + 2` lags.
For example, `start_at_bar=25` uses 27 lags. You can override this
explicitly with the `window` parameter for research or different
analysis windows.

All estimates are causal and do not repaint past values, making them 
suitable for reliable backtesting and live trading applications.
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

ArrayLike = Union[pd.Series, Sequence[float], np.ndarray]


def _as_series(src: ArrayLike) -> pd.Series:
    """Convert input to pandas Series while preserving index if present."""
    if isinstance(src, pd.Series):
        return src.astype(float)
    return pd.Series(np.asarray(src, dtype=float))


def _validate_positive_number(value: float, name: str) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive; got {value!r}")


def _resolve_window(start_at_bar: int, window: Optional[int]) -> int:
    if start_at_bar < 0:
        raise ValueError(f"start_at_bar must be >= 0; got {start_at_bar!r}")
    if window is None:
        # Default: lags 0..startAtBar+1 inclusive.
        return int(start_at_bar) + 2
    if window <= 0:
        raise ValueError(f"window must be positive; got {window!r}")
    return int(window)


def _estimate(
    src: ArrayLike,
    weights: np.ndarray,
    *,
    min_periods: Optional[int] = None,
    ignore_na: bool = False,
) -> pd.Series:
    """Apply a causal weighted-average estimate.

    Parameters
    ----------
    src:
        Price or indicator series.
    weights:
        Weight array ordered by lag, where weights[0] applies to current bar,
        weights[1] to one bar ago, and so on.
    min_periods:
        Minimum number of non-missing observations required. Defaults to full
        window length for early-bar behavior (returns NaN until window is full).
    ignore_na:
        If False, any NaN inside the rolling window returns NaN. If True, NaNs
        are ignored and remaining weights are re-normalized.
    """
    series = _as_series(src)
    weights = np.asarray(weights, dtype=float)
    window = len(weights)
    if window == 0:
        raise ValueError("weights must not be empty")
    if not np.all(np.isfinite(weights)):
        raise ValueError("weights must be finite")
    if np.sum(weights) == 0:
        raise ValueError("sum of weights must not be zero")

    if min_periods is None:
        min_periods = window

    # pandas rolling windows are oldest -> newest. Our weights are current -> oldest,
    # so reverse them before dot product.
    chronological_weights = weights[::-1]

    def weighted_average(values: np.ndarray) -> float:
        if ignore_na:
            mask = np.isfinite(values)
            if mask.sum() == 0:
                return np.nan
            w = chronological_weights[-len(values):][mask]
            return float(np.dot(values[mask], w) / np.sum(w))
        return float(np.dot(values, chronological_weights) / np.sum(chronological_weights))

    return series.rolling(window=window, min_periods=min_periods).apply(
        weighted_average, raw=True
    )


def rational_quadratic_weights(
    lookback: int,
    relative_weight: float,
    start_at_bar: int = 25,
    *,
    window: Optional[int] = None,
) -> np.ndarray:
    """Return Rational Quadratic kernel weights ordered by lag.

    Lag 0 is the current bar, lag 1 is one bar ago, etc.
    """
    _validate_positive_number(lookback, "lookback")
    _validate_positive_number(relative_weight, "relative_weight")
    window = _resolve_window(start_at_bar, window)
    i = np.arange(window, dtype=float)
    denominator = (lookback**2) * 2.0 * relative_weight
    return np.power(1.0 + (i**2 / denominator), -relative_weight)


def gaussian_weights(
    lookback: int,
    start_at_bar: int = 25,
    *,
    window: Optional[int] = None,
) -> np.ndarray:
    """Return Gaussian/RBF kernel weights ordered by lag."""
    _validate_positive_number(lookback, "lookback")
    window = _resolve_window(start_at_bar, window)
    i = np.arange(window, dtype=float)
    return np.exp(-(i**2) / (2.0 * (lookback**2)))


def periodic_weights(
    lookback: int,
    period: int,
    start_at_bar: int = 25,
    *,
    window: Optional[int] = None,
) -> np.ndarray:
    """Return Periodic kernel weights ordered by lag."""
    _validate_positive_number(lookback, "lookback")
    _validate_positive_number(period, "period")
    window = _resolve_window(start_at_bar, window)
    i = np.arange(window, dtype=float)
    return np.exp(-2.0 * (np.sin(np.pi * i / period) ** 2) / (lookback**2))


def locally_periodic_weights(
    lookback: int,
    period: int,
    start_at_bar: int = 25,
    *,
    window: Optional[int] = None,
) -> np.ndarray:
    """Return Locally Periodic kernel weights ordered by lag.

    This is the product of the Periodic and Gaussian kernels.
    """
    return periodic_weights(
        lookback, period, start_at_bar, window=window
    ) * gaussian_weights(lookback, start_at_bar, window=window)


def rational_quadratic(
    src: ArrayLike,
    lookback: int,
    relative_weight: float,
    start_at_bar: int = 25,
    *,
    window: Optional[int] = None,
    min_periods: Optional[int] = None,
    ignore_na: bool = False,
) -> pd.Series:
    """Rational Quadratic kernel estimate.

    Smaller `relative_weight` creates a smoother, more stretched-out curve.
    Larger `relative_weight` becomes closer to a Gaussian kernel.
    """
    weights = rational_quadratic_weights(
        lookback, relative_weight, start_at_bar, window=window
    )
    return _estimate(src, weights, min_periods=min_periods, ignore_na=ignore_na)


def gaussian(
    src: ArrayLike,
    lookback: int,
    start_at_bar: int = 25,
    *,
    window: Optional[int] = None,
    min_periods: Optional[int] = None,
    ignore_na: bool = False,
) -> pd.Series:
    """Gaussian/RBF kernel estimate."""
    weights = gaussian_weights(lookback, start_at_bar, window=window)
    return _estimate(src, weights, min_periods=min_periods, ignore_na=ignore_na)


def periodic(
    src: ArrayLike,
    lookback: int,
    period: int,
    start_at_bar: int = 25,
    *,
    window: Optional[int] = None,
    min_periods: Optional[int] = None,
    ignore_na: bool = False,
) -> pd.Series:
    """Periodic kernel estimate."""
    weights = periodic_weights(lookback, period, start_at_bar, window=window)
    return _estimate(src, weights, min_periods=min_periods, ignore_na=ignore_na)


def locally_periodic(
    src: ArrayLike,
    lookback: int,
    period: int,
    start_at_bar: int = 25,
    *,
    window: Optional[int] = None,
    min_periods: Optional[int] = None,
    ignore_na: bool = False,
) -> pd.Series:
    """Locally Periodic kernel estimate."""
    weights = locally_periodic_weights(lookback, period, start_at_bar, window=window)
    return _estimate(src, weights, min_periods=min_periods, ignore_na=ignore_na)


# camelCase aliases for backwards compatibility.
def rationalQuadratic(
    src: ArrayLike,
    lookback: int,
    relativeWeight: float,
    startAtBar: int = 25,
    **kwargs,
) -> pd.Series:
    return rational_quadratic(src, lookback, relativeWeight, startAtBar, **kwargs)


def locallyPeriodic(
    src: ArrayLike,
    lookback: int,
    period: int,
    startAtBar: int = 25,
    **kwargs,
) -> pd.Series:
    return locally_periodic(src, lookback, period, startAtBar, **kwargs)

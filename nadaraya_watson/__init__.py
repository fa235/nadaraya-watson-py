"""Nadaraya-Watson Kernel Estimators.

A causal, pandas/numpy library for non-repainting Nadaraya-Watson kernel estimators.

The functions return a smoothed weighted average using only current and past 
observations. They do not use future values, ensuring causal behavior suitable 
for financial time-series analysis and backtesting.
"""

from .kernels import (
    gaussian,
    rational_quadratic,
    rationalQuadratic,
    periodic,
    locally_periodic,
    locallyPeriodic,
    gaussian_weights,
    rational_quadratic_weights,
    periodic_weights,
    locally_periodic_weights,
)

__all__ = [
    "gaussian",
    "rational_quadratic",
    "rationalQuadratic",
    "periodic",
    "locally_periodic",
    "locallyPeriodic",
    "gaussian_weights",
    "rational_quadratic_weights",
    "periodic_weights",
    "locally_periodic_weights",
]

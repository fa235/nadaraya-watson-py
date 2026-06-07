import numpy as np
import pandas as pd

from nadaraya_watson import (
    gaussian,
    gaussian_weights,
    locally_periodic,
    periodic,
    rationalQuadratic,
    rational_quadratic,
    rational_quadratic_weights,
)


def test_gaussian_constant_series_returns_constant_after_window():
    close = pd.Series([10.0] * 20)
    yhat = gaussian(close, lookback=8, start_at_bar=3)  # window = 5
    assert np.isnan(yhat.iloc[:4]).all()
    assert np.allclose(yhat.dropna(), 10.0)


def test_rational_quadratic_matches_manual_weighted_average():
    close = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    weights = rational_quadratic_weights(lookback=8, relative_weight=1.0, start_at_bar=3)
    yhat = rational_quadratic(close, lookback=8, relative_weight=1.0, start_at_bar=3)
    # Last bar uses values [1,2,3,4,5] oldest->newest, weights reversed.
    expected = np.dot(close.to_numpy(), weights[::-1]) / np.sum(weights)
    assert np.isclose(yhat.iloc[-1], expected)


def test_camel_case_alias_matches_snake_case():
    close = pd.Series(np.arange(20, dtype=float))
    y1 = rational_quadratic(close, 8, 1.0, 3)
    y2 = rationalQuadratic(close, 8, 1.0, 3)
    pd.testing.assert_series_equal(y1, y2)


def test_periodic_and_locally_periodic_return_series():
    close = pd.Series(np.linspace(100, 120, 30))
    p = periodic(close, lookback=8, period=10, start_at_bar=3)
    lp = locally_periodic(close, lookback=8, period=10, start_at_bar=3)
    assert isinstance(p, pd.Series)
    assert isinstance(lp, pd.Series)
    assert p.notna().sum() > 0
    assert lp.notna().sum() > 0


def test_weight_lengths_follow_default_window():
    """Test that default window is start_at_bar + 2."""
    assert len(gaussian_weights(lookback=8, start_at_bar=25)) == 27
    assert len(rational_quadratic_weights(8, 1.0, start_at_bar=0)) == 2

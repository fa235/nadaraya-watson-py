# nadaraya-watson-py

A Python/pandas library providing non-repainting **Nadaraya-Watson kernel estimators** for financial time-series analysis:

- Rational Quadratic Kernel
- Gaussian Kernel
- Periodic Kernel
- Locally Periodic Kernel

This Python package returns causal weighted-average estimates using only the current and previous observations. It is designed for notebooks, research, and backtesting pipelines.

## About Nadaraya-Watson Estimators

Nadaraya-Watson kernels are non-parametric regression techniques that compute a local weighted average. Unlike standard indicators, these estimators:

- **Do not repaint** — once calculated, past values never change
- **Are causal** — only use current and historical data, never future data
- **Are weighted** — give more importance to nearby observations based on a kernel function
- **Are suitable for backtesting** — provide reliable signals that won't change retroactively

## License

Distributed under Mozilla Public License 2.0, <https://mozilla.org/MPL/2.0/>

## Install

From the package directory:

```bash
pip install -e .
```

## Usage

```python
import pandas as pd
import nadaraya_watson as nw

close = df["close"]

yhat1 = nw.rational_quadratic(close, lookback=8, relative_weight=1, start_at_bar=25)
yhat2 = nw.gaussian(close, lookback=16, start_at_bar=25)
yhat3 = nw.periodic(close, lookback=8, period=100, start_at_bar=25)
yhat4 = nw.locally_periodic(close, lookback=8, period=24, start_at_bar=25)
```

## Kernel Types

### Rational Quadratic
Smooth kernel with configurable tail decay. Smaller `relative_weight` creates a smoother curve; larger values approach Gaussian behavior.

```python
yhat = nw.rational_quadratic(close, lookback=8, relative_weight=1, start_at_bar=25)
```

### Gaussian (RBF)
Classic radial basis function kernel with exponential decay. Good for general-purpose smoothing.

```python
yhat = nw.gaussian(close, lookback=16, start_at_bar=25)
```

### Periodic
Captures repeating patterns at a specified period. Useful for intraday or seasonal patterns.

```python
yhat = nw.periodic(close, lookback=8, period=100, start_at_bar=25)
```

### Locally Periodic
Combines periodic and Gaussian kernels to capture both repeating trends and local smoothing.

```python
yhat = nw.locally_periodic(close, lookback=8, period=24, start_at_bar=25)
```

## Parameters

- **src** — Input price or indicator series (pandas Series, numpy array, or list)
- **lookback** — Kernel bandwidth; controls smoothness (larger = smoother)
- **relative_weight** — (Rational Quadratic only) Controls tail decay; 1.0 is typical
- **period** — (Periodic kernels only) Periodicity to capture
- **start_at_bar** — How many bars to skip before producing estimates (default: 25)
- **window** — Override default lag window size (optional)
- **min_periods** — Minimum observations required (default: full window)
- **ignore_na** — If True, NaNs inside window are ignored and weights re-normalized

## Window Behavior

By default, `start_at_bar=25` uses 27 lags (window of 27 bars). You can override this:

```python
yhat = nw.gaussian(close, lookback=16, start_at_bar=25, window=50)
```

Early rows return `NaN` until a full window is available, ensuring no-lookahead behavior.

## Development

Run tests:

```bash
pip install -e .[dev]
pytest
```

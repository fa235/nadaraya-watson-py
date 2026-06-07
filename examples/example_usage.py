import sys
from pathlib import Path

import pandas as pd

# Allows running this example directly from the source checkout before installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nadaraya_watson import gaussian, locally_periodic, periodic, rational_quadratic

# Example usage:
close = pd.Series([100, 101, 102, 101, 103, 104, 105, 103, 106, 108, 109, 111, 110])

# Example kernel estimates:
# yhat1 = rational_quadratic(close, lookback=8, relative_weight=1, start_at_bar=25)
# yhat2 = gaussian(close, lookback=16, start_at_bar=25)
# yhat3 = periodic(close, lookback=8, period=100, start_at_bar=25)
# yhat4 = locally_periodic(close, lookback=8, period=24, start_at_bar=25)
#
# For this tiny sample, use a smaller explicit window so results are not all NaN.
yhat1 = rational_quadratic(close, lookback=8, relative_weight=1, start_at_bar=25, window=5)
yhat2 = gaussian(close, lookback=16, start_at_bar=25, window=5)
yhat3 = periodic(close, lookback=8, period=100, start_at_bar=25, window=5)
yhat4 = locally_periodic(close, lookback=8, period=24, start_at_bar=25, window=5)

print(pd.DataFrame({
    "close": close,
    "rational_quadratic": yhat1,
    "gaussian": yhat2,
    "periodic": yhat3,
    "locally_periodic": yhat4,
}))

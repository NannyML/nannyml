"""Trailing averages of metric values from a single period."""

import pandas as pd


def moving_average(values: pd.Series, window: int) -> pd.Series:
    """Average the last window values. Leave incomplete averages undefined."""
    if window < 1:
        raise ValueError('window must be a positive integer.')
    return values.rolling(window=window, min_periods=window).mean()


def exponential_moving_average(values: pd.Series, alpha: float) -> pd.Series:
    """Start at the first value and give each new value weight alpha in (0, 1]."""
    return values.ewm(alpha=alpha, adjust=False).mean()

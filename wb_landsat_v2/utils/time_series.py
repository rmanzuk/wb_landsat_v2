"""
Time series utilities for irregular temporal data.

Functions for computing time-based rolling windows and aggregations
that properly handle irregular observation spacing.
"""

import numpy as np
import pandas as pd
from typing import Callable, Union


def compute_time_window_mask(
    times: Union[pd.DatetimeIndex, np.ndarray],
    window_months: int,
    center: bool = True
) -> np.ndarray:
    """
    Compute a 2D boolean mask for time-based rolling windows.
    
    Parameters
    ----------
    times : pd.DatetimeIndex or array-like
        Time points for the observations
    window_months : int
        Window size in months
    center : bool, default=True
        If True, window is centered on each observation
        If False, window is backward-looking (includes past observations only)
    
    Returns
    -------
    mask : np.ndarray (n_times, n_times)
        Boolean mask where mask[i, j] = True if observation j falls within
        the window for observation i
    
    Notes
    -----
    For centered windows: window spans from -window_months/2 to +window_months/2
    For backward windows: window spans from -window_months to 0
    
    This approach handles irregular time spacing by computing actual time differences
    between all pairs of observations.
    """
    times = pd.DatetimeIndex(times)
    n_times = len(times)
    
    # Compute pairwise time differences in days
    # times_array shape: (n_times, 1), broadcasting creates (n_times, n_times)
    times_days = (times - pd.Timestamp('1970-01-01')).days.values
    time_diffs = times_days[:, np.newaxis] - times_days[np.newaxis, :]  # i - j
    
    # Convert window from months to approximate days (30.44 days per month on average)
    days_per_month = 30.436875  # 365.2425 / 12
    window_days = window_months * days_per_month
    
    if center:
        # Centered window: |time_diff| <= window_days / 2
        half_window = window_days / 2
        mask = np.abs(time_diffs) <= half_window
    else:
        # Backward-looking window: 0 <= time_diff <= window_days
        # (includes current observation and all past observations within window)
        mask = (time_diffs >= 0) & (time_diffs <= window_days)
    
    return mask


def apply_rolling_with_mask(
    values: Union[np.ndarray, list],
    mask: np.ndarray,
    func: Union[str, Callable] = 'mean'
) -> np.ndarray:
    """
    Apply a rolling aggregation using a precomputed window mask.
    
    Parameters
    ----------
    values : array-like
        Values to aggregate
    mask : np.ndarray (n_times, n_times)
        Boolean mask from compute_time_window_mask
    func : str or callable, default='mean'
        Aggregation function ('mean', 'sum', 'median', 'std', etc.)
        or a callable that accepts an array
    
    Returns
    -------
    result : np.ndarray
        Aggregated values for each time point
    """
    values = np.asarray(values)
    n_times = len(values)
    result = np.full(n_times, np.nan)
    
    # Get aggregation function
    if func == 'mean':
        agg_func = np.nanmean
    elif func == 'sum':
        agg_func = np.nansum
    elif func == 'median':
        agg_func = np.nanmedian
    elif func == 'std':
        agg_func = np.nanstd
    elif callable(func):
        agg_func = func
    else:
        raise ValueError(f"Unsupported aggregation function: {func}")
    
    # Apply aggregation for each time point
    for i in range(n_times):
        window_vals = values[mask[i, :]]
        if len(window_vals) > 0:
            result[i] = agg_func(window_vals)
    
    return result

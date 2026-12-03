"""
Discharge voltage curve extraction

Function: linearly interpolate the discharge-segment V(t) of each cycle to a uniform length of target_len points
Used as the raw time-series input stream of PFT-Net

From the parameter document:
  - Linearly interpolated to a uniform length of 128 points
  - t normalized to [0, 1]
  - V kept in the original unit (Volt)
"""

import numpy as np
from typing import Optional


def extract_voltage_curve(cycle, target_len: int = 128) -> Optional[np.ndarray]:
    """
    Extract a uniform-length voltage curve from the discharge segment

    Args:
        cycle: CycleData object
        target_len: target number of interpolation points

    Returns:
        V_interp: voltage curve of shape (target_len,); a NaN array is returned if it cannot be extracted
    """
    # Get the discharge-segment data
    if cycle.dis_start is not None and cycle.dis_end is not None:
        V_dis = cycle.V[cycle.dis_start:cycle.dis_end + 1]
        t_dis = cycle.t[cycle.dis_start:cycle.dis_end + 1]
    else:
        # Fallback: identify the discharge segment by the current sign
        dis_mask = cycle.I < -0.01
        if dis_mask.sum() < 10:
            return np.full(target_len, np.nan)
        V_dis = cycle.V[dis_mask]
        t_dis = cycle.t[dis_mask]

    if len(V_dis) < 10:
        return np.full(target_len, np.nan)

    # Normalize t to [0, 1]
    t_norm = (t_dis - t_dis[0]) / (t_dis[-1] - t_dis[0] + 1e-9)

    # Target uniform sampling points
    t_target = np.linspace(0, 1, target_len)

    # Linear interpolation
    V_interp = np.interp(t_target, t_norm, V_dis)

    return V_interp


def extract_voltage_curve_with_features(cycle, target_len: int = 128) -> dict:
    """
    Extract the voltage curve plus basic statistical features

    Returns:
        dict with:
          - v_curve: shape (target_len,) — interpolated voltage curve
          - v_mean: mean
          - v_std: standard deviation
          - v_initial: mean of the first 10 points
          - v_final: mean of the last 10 points
          - v_drop: total voltage drop
    """
    v_curve = extract_voltage_curve(cycle, target_len)
    if v_curve is None or np.all(np.isnan(v_curve)):
        return {
            'v_curve': np.full(target_len, np.nan),
            'v_mean': np.nan, 'v_std': np.nan,
            'v_initial': np.nan, 'v_final': np.nan, 'v_drop': np.nan,
        }

    return {
        'v_curve': v_curve,
        'v_mean': float(np.mean(v_curve)),
        'v_std': float(np.std(v_curve)),
        'v_initial': float(np.mean(v_curve[:10])),
        'v_final': float(np.mean(v_curve[-10:])),
        'v_drop': float(v_curve[:10].mean() - v_curve[-10:].mean()),
    }

"""
Feature C: internal resistance R — based on the archive_C_R.py framework
===========================================
Formula (paper parameter document):
  R = |mean of the first 5 V_dis points - mean of the last 5 V_rest points| / |mean of the first 5 I_dis points| × 1000
  N = 5 (5 points taken on each side)

Key logic (archive_C):
  Find the last N rest points before the discharge onset → take their mean, rather than simply taking points near rest_end
"""

import numpy as np
from typing import Optional


def extract_resistance(cycle, N: int = 5) -> Optional[float]:
    """
    Compute the DC internal resistance at the rest→discharge transition (based on the archive_C logic)

    Steps (consistent with archive_C):
    1. Find all rest points (|I| < 0.01) and discharge points (I < -0.01)
    2. Take the first N discharge points
    3. Find the last N rest points before the first discharge point
    4. R = |V_dis_avg - V_rest_avg| / |I_dis_avg| × 1000

    Args:
        cycle: CycleData object
        N: number of points taken on each side (paper = 5)

    Returns:
        R (mΩ); NaN if it cannot be computed
    """
    I = cycle.I
    V = cycle.V

    rest_mask = np.abs(I) < 0.01
    dis_mask = I < -0.01

    rest_idx = np.where(rest_mask)[0]
    dis_idx = np.where(dis_mask)[0]

    if len(rest_idx) < N or len(dis_idx) < N:
        return np.nan

    # First N points on the discharge side (archive_C logic)
    ds = dis_idx[:N]
    dis_first = ds[0]

    # Rest side: the last N rest points before the first discharge point (archive_C logic)
    rs_before = rest_idx[rest_idx < dis_first]
    if len(rs_before) < N:
        return np.nan
    reN = rs_before[-N:]

    # Means
    V_rest_avg = float(np.mean(V[reN]))
    V_dis_avg = float(np.mean(V[ds]))
    I_dis_avg = float(np.mean(np.abs(I[ds])))

    if I_dis_avg < 1e-9:
        return np.nan

    # R (mΩ) — paper formula
    R = abs(V_dis_avg - V_rest_avg) / I_dis_avg * 1000.0

    # Plausibility check
    if R < 5 or R > 500:
        return np.nan

    return float(R)

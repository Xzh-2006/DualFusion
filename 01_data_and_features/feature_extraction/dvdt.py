"""
Feature A: dV/dt (voltage change rate) — based on the archive_A_dVdt.py framework
=========================================================
Formula (paper parameter document): dV/dt = (V_{i+5} - V_i) / (t_{i+5} - t_i), step=5
Phase segmentation: CC charge (I>3.5A) / CV charge (0.01<I≤3.5A) / rest (|I|<0.01) / discharge (I<-0.01)
Extracted scalars: IR_drop, dVdt_plateau_mean, dVdt_end_peak
"""

import numpy as np
from typing import Dict, Tuple, Optional


def split_phases(I: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Segment phases by current (consistent with archive_A)
    CC charge:  I > 3.5A
    CV charge:  0.01 < I <= 3.5A
    Rest:       |I| < 0.01
    Discharge:  I < -0.01
    """
    return {
        'CC_charge': I > 3.5,
        'CV_charge': (I > 0.01) & (I <= 3.5),
        'charge':   I > 0.01,
        'rest':   np.abs(I) < 0.01,
        'discharge':   I < -0.01,
    }


def compute_dVdt(V: np.ndarray, t: np.ndarray, step: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Core formula (paper): dV/dt = (V_{i+step} - V_i) / (t_{i+step} - t_i)
    """
    if len(V) <= step:
        return np.array([]), np.array([])

    dV = V[step:] - V[:-step]
    dt = t[step:] - t[:-step]
    ok = dt > 0.001
    dvdt = dV[ok] / dt[ok]  # V/s
    V_mid = (V[:-step][ok] + V[step:][ok]) / 2
    return V_mid, dvdt


def extract_dvdt(cycle, step: int = 5) -> Dict:
    """
    Extract dV/dt features from a single cycle (scalars used as model inputs)

    Returns 3 scalar features:
      ir_drop:          IR drop at discharge onset = |V_dis[0] - V_dis[50]| (V)
      dvdt_plateau_mean: mean absolute dV/dt over the discharge plateau region [3.6V, 4.0V] (V/s)
      dvdt_end_peak:     maximum absolute dV/dt at the discharge end (< 3.2V) (V/s)
    """
    V = cycle.V
    I = cycle.I
    t = cycle.t

    masks = split_phases(I)
    dis_mask = masks['discharge']

    result = {'ir_drop': 0.0, 'dvdt_plateau_mean': 0.0, 'dvdt_end_peak': 0.0}

    # IR_drop: voltage drop over the first 50 points at discharge onset (paper parameters)
    dis_idx = np.where(dis_mask)[0]
    if len(dis_idx) >= 50:
        V_dis_start = V[dis_idx[:50]]
        result['ir_drop'] = float(np.abs(V_dis_start[0] - V_dis_start[-1]))

    # dV/dt of the discharge segment
    if dis_mask.sum() > step:
        Vd = V[dis_mask]
        td = t[dis_mask]
        V_mid, dvdt = compute_dVdt(Vd, td, step)

        if len(dvdt) > 0:
            # dVdt_plateau_mean: plateau region [3.6V, 4.0V] (paper parameters)
            plateau = (V_mid >= 3.6) & (V_mid <= 4.0)
            if plateau.sum() > 10:
                result['dvdt_plateau_mean'] = float(np.mean(np.abs(dvdt[plateau])))

            # dVdt_end_peak: end region < 3.2V (paper parameters)
            end = V_mid < 3.2
            if end.sum() > 0:
                result['dvdt_end_peak'] = float(np.max(np.abs(dvdt[end])))

    return result

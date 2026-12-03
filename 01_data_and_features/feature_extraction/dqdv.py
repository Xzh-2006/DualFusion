"""
Feature B: dQ/dV (ICA) — based on the archive_B_dQdV.py framework
===================================================
Formula (paper parameter document): dQ/dV = |Q_{i+5} - Q_i| / |V_{i+5} - V_i|, step=5
Phase segmentation: CC charge / CV charge / discharge (consistent with the archive)
Extracted scalar: ICA_peak = maximum dQ/dV over [3.5V, 3.8V]

Important: for XJTU, the charge_capacity_in_Ah / discharge_capacity_in_Ah fields are mostly 0,
      so Q must be built by current integration (build_cumulative_capacity).
"""

import numpy as np
from typing import Dict, Tuple


def split_phases(I: np.ndarray) -> Dict[str, np.ndarray]:
    """Consistent with archive_B"""
    return {
        'CC_charge': I > 3.5,
        'CV_charge': (I > 0.01) & (I <= 3.5),
        'charge':   I > 0.01,
        'rest':   np.abs(I) < 0.01,
        'discharge':   I < -0.01,
    }


def build_cumulative_capacity(I: np.ndarray, t: np.ndarray,
                               is_discharge: bool = True) -> np.ndarray:
    """
    Build the cumulative capacity Q by current integration (fixes the issue of Q fields being 0 in the pkl)

    Q_cum[k] = Σ_{j=0}^{k} (|I_j| * dt_j) / 3600  [Ah]
    """
    Q = np.zeros(len(I), dtype=np.float64)
    if len(I) < 2:
        return Q
    dt = np.diff(t)
    I_eff = np.abs((I[:-1] + I[1:]) / 2) if is_discharge else (I[:-1] + I[1:]) / 2
    dQ = I_eff * dt / 3600.0
    Q[1:] = np.cumsum(dQ)
    return Q


def compute_dQdV(V: np.ndarray, Q: np.ndarray, step: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Core formula (paper): dQ/dV = |Q_{i+step} - Q_i| / |V_{i+step} - V_i|
    """
    if len(V) <= step:
        return np.array([]), np.array([])

    dV = np.abs(V[step:] - V[:-step])
    dQ = np.abs(Q[step:] - Q[:-step])
    ok = dV > 1e-6
    dqdv = dQ[ok] / dV[ok]  # Ah/V
    V_mid = (V[:-step][ok] + V[step:][ok]) / 2
    return V_mid, dqdv


def extract_dqdv(cycle, step: int = 5) -> Dict:
    """
    Extract dQ/dV (ICA) features from a single cycle

    Returns:
      ica_peak:        maximum dQ/dV over [3.5V, 3.8V] in the discharge segment (H2→H1 phase-transition peak, Ah/V)
      ica_peak_voltage: voltage at the peak (V)
    """
    V = cycle.V
    I = cycle.I
    t = cycle.t

    masks = split_phases(I)
    result = {'ica_peak': 0.0, 'ica_peak_voltage': np.nan}

    # === Discharge-segment ICA (paper: dQ/dV of CCD discharge) ===
    dis_mask = masks['discharge']
    if dis_mask.sum() > step:
        Vd = V[dis_mask]
        Id = I[dis_mask]
        td = t[dis_mask]
        # Build Q by current integration (fixes the issue of Q fields being 0 in the pkl)
        Qd = build_cumulative_capacity(Id, td, is_discharge=True)
        V_mid, dqdv = compute_dQdV(Vd, Qd, step)

        if len(dqdv) > 0:
            # ICA_peak: [3.5V, 3.8V] (paper parameters)
            peak_mask = (V_mid >= 3.5) & (V_mid <= 3.8)
            if peak_mask.sum() > 0:
                idx = np.argmax(dqdv[peak_mask])
                result['ica_peak'] = float(dqdv[peak_mask][idx])
                result['ica_peak_voltage'] = float(V_mid[peak_mask][idx])

    # === Charge-segment ICA (CCC; paper: filter V > 4.19V) ===
    cc_mask = masks['CC_charge'] & (V <= 4.19)
    if cc_mask.sum() > step:
        Vc = V[cc_mask]
        Ic = I[cc_mask]
        tc = t[cc_mask]
        Qc = build_cumulative_capacity(Ic, tc, is_discharge=False)
        V_mid_c, dqdv_c = compute_dQdV(Vc, Qc, step)
        result['dqdv_chg'] = dqdv_c if len(dqdv_c) > 0 else np.array([])
        result['V_mid_chg'] = V_mid_c
    else:
        result['dqdv_chg'] = np.array([])

    return result

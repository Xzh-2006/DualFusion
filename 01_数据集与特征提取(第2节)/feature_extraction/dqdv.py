"""
特征 B：dQ/dV (ICA) — 基于 archive_B_dQdV.py 框架
===================================================
公式（最新论文参数.md）：dQ/dV = |Q_{i+5} - Q_i| / |V_{i+5} - V_i|，step=5
阶段分割：CC充电 / CV充电 / 放电（与 archive 一致）
提取标量：ICA_peak = [3.5V, 3.8V] 区间 dQ/dV 最大值

重要：XJTU 的 charge_capacity_in_Ah / discharge_capacity_in_Ah 字段多为 0，
      因此 Q 必须用电流积分构建（build_cumulative_capacity）。
"""

import numpy as np
from typing import Dict, Tuple


def split_phases(I: np.ndarray) -> Dict[str, np.ndarray]:
    """与 archive_B 一致"""
    return {
        'CC充电': I > 3.5,
        'CV充电': (I > 0.01) & (I <= 3.5),
        '充电':   I > 0.01,
        '休息':   np.abs(I) < 0.01,
        '放电':   I < -0.01,
    }


def build_cumulative_capacity(I: np.ndarray, t: np.ndarray,
                               is_discharge: bool = True) -> np.ndarray:
    """
    从电流积分构建累积容量 Q（修复 pkl 中 Q 字段为 0 的问题）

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
    核心公式（论文）：dQ/dV = |Q_{i+step} - Q_i| / |V_{i+step} - V_i|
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
    从单循环提取 dQ/dV (ICA) 特征

    返回：
      ica_peak:        放电段 [3.5V, 3.8V] dQ/dV 最大值（H2→H1 相变峰, Ah/V）
      ica_peak_voltage: 峰对应的电压 (V)
    """
    V = cycle.V
    I = cycle.I
    t = cycle.t

    masks = split_phases(I)
    result = {'ica_peak': 0.0, 'ica_peak_voltage': np.nan}

    # === 放电段 ICA（论文：CCD 放电的 dQ/dV） ===
    dis_mask = masks['放电']
    if dis_mask.sum() > step:
        Vd = V[dis_mask]
        Id = I[dis_mask]
        td = t[dis_mask]
        # 电流积分构建 Q（修复 pkl Q 字段为 0）
        Qd = build_cumulative_capacity(Id, td, is_discharge=True)
        V_mid, dqdv = compute_dQdV(Vd, Qd, step)

        if len(dqdv) > 0:
            # ICA_peak: [3.5V, 3.8V]（论文参数）
            peak_mask = (V_mid >= 3.5) & (V_mid <= 3.8)
            if peak_mask.sum() > 0:
                idx = np.argmax(dqdv[peak_mask])
                result['ica_peak'] = float(dqdv[peak_mask][idx])
                result['ica_peak_voltage'] = float(V_mid[peak_mask][idx])

    # === 充电段 ICA（CCC，论文：过滤 V > 4.19V） ===
    cc_mask = masks['CC充电'] & (V <= 4.19)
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

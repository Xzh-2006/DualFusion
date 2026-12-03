"""
特征 A：dV/dt（电压变化率）— 基于 archive_A_dVdt.py 框架
=========================================================
公式（最新论文参数.md）：dV/dt = (V_{i+5} - V_i) / (t_{i+5} - t_i)，step=5
阶段分割：CC充电(I>3.5A) / CV充电(0.01<I≤3.5A) / 休息(|I|<0.01) / 放电(I<-0.01)
提取标量：IR_drop, dVdt_plateau_mean, dVdt_end_peak
"""

import numpy as np
from typing import Dict, Tuple, Optional


def split_phases(I: np.ndarray) -> Dict[str, np.ndarray]:
    """
    按电流分割阶段（与 archive_A 一致）
    CC充电: I > 3.5A
    CV充电: 0.01 < I <= 3.5A
    休息:   |I| < 0.01
    放电:   I < -0.01
    """
    return {
        'CC充电': I > 3.5,
        'CV充电': (I > 0.01) & (I <= 3.5),
        '充电':   I > 0.01,
        '休息':   np.abs(I) < 0.01,
        '放电':   I < -0.01,
    }


def compute_dVdt(V: np.ndarray, t: np.ndarray, step: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """
    核心公式（论文）：dV/dt = (V_{i+step} - V_i) / (t_{i+step} - t_i)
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
    从单循环提取 dV/dt 特征（标量用于模型输入）

    返回 3 个标量特征：
      ir_drop:          放电起始 IR drop = |V_dis[0] - V_dis[50]| (V)
      dvdt_plateau_mean: 放电平台区 [3.6V, 4.0V] dV/dt 绝对值均值 (V/s)
      dvdt_end_peak:     放电末端 < 3.2V dV/dt 绝对值最大值 (V/s)
    """
    V = cycle.V
    I = cycle.I
    t = cycle.t

    masks = split_phases(I)
    dis_mask = masks['放电']

    result = {'ir_drop': 0.0, 'dvdt_plateau_mean': 0.0, 'dvdt_end_peak': 0.0}

    # IR_drop: 放电起始 50 个点的电压降（论文参数）
    dis_idx = np.where(dis_mask)[0]
    if len(dis_idx) >= 50:
        V_dis_start = V[dis_idx[:50]]
        result['ir_drop'] = float(np.abs(V_dis_start[0] - V_dis_start[-1]))

    # 放电段 dV/dt
    if dis_mask.sum() > step:
        Vd = V[dis_mask]
        td = t[dis_mask]
        V_mid, dvdt = compute_dVdt(Vd, td, step)

        if len(dvdt) > 0:
            # dVdt_plateau_mean: 平台区 [3.6V, 4.0V]（论文参数）
            plateau = (V_mid >= 3.6) & (V_mid <= 4.0)
            if plateau.sum() > 10:
                result['dvdt_plateau_mean'] = float(np.mean(np.abs(dvdt[plateau])))

            # dVdt_end_peak: 末端 < 3.2V（论文参数）
            end = V_mid < 3.2
            if end.sum() > 0:
                result['dvdt_end_peak'] = float(np.max(np.abs(dvdt[end])))

    return result

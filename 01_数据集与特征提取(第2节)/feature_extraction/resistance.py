"""
特征 C：内阻 R — 基于 archive_C_R.py 框架
===========================================
公式（最新论文参数.md）：
  R = |V_dis前5点均值 - V_rest后5点均值| / |I_dis前5点均值| × 1000
  N = 5（两侧各取 5 个点）

关键逻辑（archive_C）：
  找放电起始前的最后 N 个休息点 → 取均值，不是简单取 rest_end 附近的点
"""

import numpy as np
from typing import Optional


def extract_resistance(cycle, N: int = 5) -> Optional[float]:
    """
    计算 rest→discharge 切换瞬间的直流内阻（基于 archive_C 逻辑）

    步骤（与 archive_C 一致）：
    1. 找所有休息点 (|I| < 0.01) 和放电点 (I < -0.01)
    2. 取放电前 N 点
    3. 找放电第一点之前最后 N 个休息点
    4. R = |V_dis_avg - V_rest_avg| / |I_dis_avg| × 1000

    Args:
        cycle: CycleData 对象
        N: 两侧各取点数（论文=5）

    Returns:
        R (mΩ)，无法计算返回 NaN
    """
    I = cycle.I
    V = cycle.V

    rest_mask = np.abs(I) < 0.01
    dis_mask = I < -0.01

    rest_idx = np.where(rest_mask)[0]
    dis_idx = np.where(dis_mask)[0]

    if len(rest_idx) < N or len(dis_idx) < N:
        return np.nan

    # 放电侧前 N 点（archive_C 逻辑）
    ds = dis_idx[:N]
    dis_first = ds[0]

    # 休息侧：放电第一点之前最后 N 个休息点（archive_C 逻辑）
    rs_before = rest_idx[rest_idx < dis_first]
    if len(rs_before) < N:
        return np.nan
    reN = rs_before[-N:]

    # 均值
    V_rest_avg = float(np.mean(V[reN]))
    V_dis_avg = float(np.mean(V[ds]))
    I_dis_avg = float(np.mean(np.abs(I[ds])))

    if I_dis_avg < 1e-9:
        return np.nan

    # R (mΩ) — 论文公式
    R = abs(V_dis_avg - V_rest_avg) / I_dis_avg * 1000.0

    # 合理性检查
    if R < 5 or R > 500:
        return np.nan

    return float(R)

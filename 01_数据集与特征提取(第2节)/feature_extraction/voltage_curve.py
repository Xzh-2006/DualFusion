"""
放电电压曲线提取

功能：将每个循环的放电段 V(t) 线性插值到统一长度 target_len 点
用于作为 PFT-Net 的原始时序流输入

来自参数文档：
  - 线性插值到统一长度 128 点
  - t 归一化到 [0, 1]
  - V 保留原始 Volt 单位
"""

import numpy as np
from typing import Optional


def extract_voltage_curve(cycle, target_len: int = 128) -> Optional[np.ndarray]:
    """
    从放电段提取统一长度的电压曲线

    Args:
        cycle: CycleData 对象
        target_len: 目标插值点数

    Returns:
        V_interp: shape (target_len,) 的电压曲线，如果无法提取则返回 NaN 数组
    """
    # 获取放电段数据
    if cycle.dis_start is not None and cycle.dis_end is not None:
        V_dis = cycle.V[cycle.dis_start:cycle.dis_end + 1]
        t_dis = cycle.t[cycle.dis_start:cycle.dis_end + 1]
    else:
        # 后备：用电流符号识别放电段
        dis_mask = cycle.I < -0.01
        if dis_mask.sum() < 10:
            return np.full(target_len, np.nan)
        V_dis = cycle.V[dis_mask]
        t_dis = cycle.t[dis_mask]

    if len(V_dis) < 10:
        return np.full(target_len, np.nan)

    # t 归一化到 [0, 1]
    t_norm = (t_dis - t_dis[0]) / (t_dis[-1] - t_dis[0] + 1e-9)

    # 目标均匀采样点
    t_target = np.linspace(0, 1, target_len)

    # 线性插值
    V_interp = np.interp(t_target, t_norm, V_dis)

    return V_interp


def extract_voltage_curve_with_features(cycle, target_len: int = 128) -> dict:
    """
    提取电压曲线 + 基本统计特征

    Returns:
        dict with:
          - v_curve: shape (target_len,) — 插值后的电压曲线
          - v_mean: 均值
          - v_std: 标准差
          - v_initial: 前 10 点均值
          - v_final: 后 10 点均值
          - v_drop: 总压降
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

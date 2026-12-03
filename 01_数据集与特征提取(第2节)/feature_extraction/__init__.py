"""
特征提取模块 — 基于论文参数 + archive 代码框架

A: dV/dt (dvdt.py)     — step=5, CC/CV分离
B: dQ/dV (dqdv.py)     — step=5, 电流积分Q
C: R     (resistance.py) — N=5, 休息→放电切换
"""

from .dvdt import extract_dvdt, split_phases as split_phases_dvdt
from .dqdv import extract_dqdv, build_cumulative_capacity
from .resistance import extract_resistance
from .voltage_curve import extract_voltage_curve, extract_voltage_curve_with_features
from .build_dataset import extract_per_cycle_features, build_feature_dataset, FeatureDataset

__all__ = [
    'extract_dvdt',
    'extract_dqdv',
    'extract_resistance',
    'extract_voltage_curve',
    'extract_voltage_curve_with_features',
    'extract_per_cycle_features',
    'build_feature_dataset',
    'FeatureDataset',
]

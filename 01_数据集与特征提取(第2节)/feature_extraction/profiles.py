# -*- coding: utf-8 -*-
"""
分体系特征提取配置（修复版，2026-10-15）
- 电压窗口按化学体系/数据源设定（依据实测 dV/dt、dQ/dV 分箱）
- R 合理性区间按电池规格设定
- 电流相位阈值：A 级电流沿用原 0.01A（与旧版完全一致，保证回归）；
  mA 级电流按自身量级相对化
"""
import numpy as np

# 电压窗口：plateau=(lo,hi), end=末端电压上限, ica=(lo,hi)
PROFILES = {
    # 常规锂电 NMC（原窗口，不变）：覆盖 XJTU/CALCE/Tongji/Stanford/ISU_ILCC/HNEI 等
    'nmc': dict(plateau=(3.60, 4.00), end=3.20, ica=(3.50, 3.80), r_range=(5, 500)),
    # LFP（HUST/MATR）：实测最平区 HUST[3.20,3.25] MATR[3.10,3.15]，dQ/dV 峰 [3.1,3.2]
    'lfp': dict(plateau=(3.10, 3.25), end=3.00, ica=(3.05, 3.35), r_range=(5, 500)),
    # RWTH 部分循环（3.5–3.9V）：原窗口不可达，按实测放电段 3.50–3.67V 设定
    'rwth': dict(plateau=(3.60, 3.75), end=3.55, ica=(3.50, 3.75), r_range=(5, 500)),
    # 水系锌离子（0.8–1.8V）：实测最平区 [1.4,1.5]；dQ/dV 无尖锐峰（斜坡型曲线），
    # 取 [1.25,1.55] 内最大值，论文需如实说明
    'zn': dict(plateau=(1.35, 1.55), end=1.00, ica=(1.25, 1.55), r_range=(100, 500000)),
    # CALB 工业大电芯：实测内阻 ~2–3 mΩ，原 [5,500] 下限过高
    'calb': dict(plateau=(3.60, 4.00), end=3.20, ica=(3.50, 3.80), r_range=(0.5, 50)),
    # 钠离子：A/B 特征原窗口可用；R 区间放宽（静置段短，单点近似）
    'naion': dict(plateau=(3.60, 4.00), end=3.20, ica=(3.50, 3.80), r_range=(0.5, 500)),
}

# 数据源 → profile 映射（论文的 4 个基准数据集）
SOURCE_PROFILE = {
    'HUST': 'lfp', 'MATR': 'lfp',
    'RWTH': 'rwth',
    'ZN-coin': 'zn',
    'CALB': 'calb',
    'NA-ion': 'naion',
    # 其余 11 个锂电来源（含 SNL）用默认 nmc；SNL 单独定位
}


def get_profile(name):
    return PROFILES.get(name, PROFILES['nmc'])


def current_threshold(I, base=0.01, rel=0.05, floor=1e-6):
    """
    相位判定电流阈值：
    - A 级电流（p99|I| >= base）：返回 base（0.01A），与旧版完全一致
    - mA 级电流：按自身量级相对化 max(p99*rel, floor)
    """
    if len(I) == 0:
        return base
    p99 = float(np.percentile(np.abs(I), 99))
    if p99 >= base:
        return base
    return max(p99 * rel, floor)

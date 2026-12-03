"""
批量特征提取与缓存

功能：
  1. 对单个电池提取所有循环的 5 维物理特征 + 128 点电压曲线
  2. 缓存为 .pt 文件（PyTorch 张量），供所有模型复用
  3. 构建 PyTorch Dataset 用于训练

特征维度（来自参数文档）：
  phys_features: (n_cycles, 5)
    [0] IR_drop           — |V_dis[0] - V_dis[50]| (V)
    [1] dVdt_plateau_mean — 平台区 [3.6V, 4.0V] dV/dt 均值 (V/s)
    [2] dVdt_end_peak     — 末端 < 3.2V dV/dt 最大值 (V/s)
    [3] ICA_peak          — [3.5V, 3.8V] dQ/dV 最大值 (Ah/V)
    [4] R                 — 直流内阻 (mΩ)

  v_curves: (n_cycles, 128)
    放电电压曲线插值到 128 均匀点

  capacities: (n_cycles,)
    每循环放电容量 (Ah) — SOH 标签

数据缓存格式 (.pt)：
  {
    'features':      tensor (n_cycles, 5),
    'v_curves':      tensor (n_cycles, 128),
    'capacities':    tensor (n_cycles,),
    'valid_mask':    tensor (n_cycles,),   — 特征全有效的循环
    'battery_id':    str,
    'dataset_name':  str,
  }
"""

import os
import sys
import pickle
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from torch.utils.data import Dataset

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loader import BatteryDataLoader, BatteryData, CycleData
from feature_extraction.dvdt import extract_dvdt
from feature_extraction.dqdv import extract_dqdv
from feature_extraction.resistance import extract_resistance
from feature_extraction.voltage_curve import extract_voltage_curve


def extract_per_cycle_features(cycle: CycleData,
                                step: int = 5,
                                N: int = 5,
                                target_len: int = 128) -> Dict:
    """
    从单个循环提取全部特征

    Args:
        cycle: CycleData 对象
        step: 差分步长
        N: 内阻计算取点数
        target_len: 电压曲线插值点数

    Returns:
        dict with:
          - features: (5,) — 5维物理特征
          - v_curve: (128,) — 放电电压曲线
          - capacity: float — 放电容量 (Ah)
          - valid: bool — 所有特征是否有效
    """
    # 特征 A: dV/dt
    dvdt_result = extract_dvdt(cycle, step=step)
    ir_drop = dvdt_result.get('ir_drop', 0.0)
    dvdt_plateau = dvdt_result.get('dvdt_plateau_mean', 0.0)
    dvdt_end = dvdt_result.get('dvdt_end_peak', 0.0)

    # 特征 B: dQ/dV
    dqdv_result = extract_dqdv(cycle, step=step)
    ica_peak = dqdv_result.get('ica_peak', 0.0)

    # 特征 C: R
    R = extract_resistance(cycle, N=N)
    if R is None or np.isnan(R):
        R = 0.0

    # 构建特征向量
    features = np.array([ir_drop, dvdt_plateau, dvdt_end, ica_peak, R], dtype=np.float32)

    # 放电电压曲线
    v_curve = extract_voltage_curve(cycle, target_len=target_len)

    # SOH 标签 = 放电容量
    capacity = cycle.q_dis if cycle.q_dis is not None else np.nan

    # 有效性检查
    valid = True
    if np.any(np.isnan(features)):
        valid = False
    if v_curve is None or np.any(np.isnan(v_curve)):
        valid = False
    if np.isnan(capacity) or capacity <= 0.01:
        valid = False

    return {
        'features': features,      # (5,)
        'v_curve': v_curve if v_curve is not None else np.full(target_len, np.nan, dtype=np.float32),
        'capacity': float(capacity) if not np.isnan(capacity) else 0.0,
        'valid': valid,
    }


def build_features_for_battery(battery: BatteryData,
                                step: int = 5,
                                N: int = 5,
                                target_len: int = 128,
                                min_discharge_points: int = 100) -> Dict:
    """
    对单个电池的所有循环提取特征并打包

    Args:
        battery: BatteryData 对象
        step: 差分步长
        N: 内阻计算取点数
        target_len: 电压曲线插值点数
        min_discharge_points: 放电段最少采样点

    Returns:
        dict（可直接保存为 .pt 文件）
    """
    n_cycles = len(battery.cycles)

    features_list = []
    v_curves_list = []
    capacities_list = []
    valid_list = []

    for cycle in battery.cycles:
        # 预检查：放电段足够长
        if cycle.dis_start is not None and cycle.dis_end is not None:
            dis_len = cycle.dis_end - cycle.dis_start + 1
            if dis_len < min_discharge_points:
                valid_list.append(False)
                features_list.append(np.zeros(5, dtype=np.float32))
                v_curves_list.append(np.full(target_len, np.nan, dtype=np.float32))
                capacities_list.append(0.0)
                continue
        else:
            valid_list.append(False)
            features_list.append(np.zeros(5, dtype=np.float32))
            v_curves_list.append(np.full(target_len, np.nan, dtype=np.float32))
            capacities_list.append(0.0)
            continue

        result = extract_per_cycle_features(cycle, step=step, N=N, target_len=target_len)
        features_list.append(result['features'])
        v_curves_list.append(result['v_curve'])
        capacities_list.append(result['capacity'])
        valid_list.append(result['valid'])

    # 转为张量
    features = torch.from_numpy(np.stack(features_list)).float()       # (n_cycles, 5)
    v_curves = torch.from_numpy(np.stack(v_curves_list)).float()       # (n_cycles, 128)
    capacities = torch.tensor(capacities_list, dtype=torch.float32)    # (n_cycles,)
    valid_mask = torch.tensor(valid_list, dtype=torch.bool)            # (n_cycles,)

    # 前向填充无效循环，防止 NaN 传播到模型
    # 电压曲线中的 NaN → GRU 产生 NaN
    for t in range(1, len(valid_mask)):
        if not valid_mask[t]:
            valid_mask[t] = True  # 标记为"有效"（不再跳过）
            # 用前一个有效值填充
            features[t] = features[t-1].clone()
            v_curves[t] = v_curves[t-1].clone()
            capacities[t] = capacities[t-1].clone()

    return {
        'features': features,
        'v_curves': v_curves,
        'capacities': capacities,
        'valid_mask': valid_mask,
        'battery_id': battery.battery_id,
        'dataset_name': battery.dataset_name,
    }


def build_feature_dataset(data_root: str = 'dataset',
                           cache_dir: str = 'cached_features',
                           step: int = 5,
                           N: int = 5,
                           target_len: int = 128,
                           datasets: Optional[List[str]] = None) -> int:
    """
    批量提取所有数据集的电池特征并缓存

    Args:
        data_root: 原始数据目录
        cache_dir: 缓存输出目录
        step: 差分步长
        N: 内阻取点数
        target_len: 电压曲线长度
        datasets: 要处理的数据集列表，None=全部

    Returns:
        处理的电池总数
    """
    loader = BatteryDataLoader()
    root = Path(data_root)
    cache_root = Path(cache_dir)
    SKIP = {'READMEs', 'Life labels', 'seen_unseen_labels'}

    total = 0
    for ds_dir in sorted(root.iterdir()):
        if not ds_dir.is_dir() or ds_dir.name in SKIP:
            continue
        if datasets is not None and ds_dir.name not in datasets:
            continue

        ds_cache_dir = cache_root / ds_dir.name
        ds_cache_dir.mkdir(parents=True, exist_ok=True)

        pkl_files = sorted(ds_dir.glob('*.pkl'))
        print(f'Processing {ds_dir.name} ({len(pkl_files)} files)...', end=' ')

        n_done = 0
        for pkl_path in pkl_files:
            cache_path = ds_cache_dir / f'{pkl_path.stem}.pt'

            # 如果已缓存则跳过
            if cache_path.exists():
                n_done += 1
                continue

            try:
                battery = loader.load(pkl_path)
                data = build_features_for_battery(
                    battery, step=step, N=N, target_len=target_len
                )
                torch.save(data, cache_path)
                n_done += 1
            except Exception as e:
                print(f'\n  ERROR {pkl_path.name}: {e}')

        total += n_done
        print(f'{n_done} cached')

    print(f'\nTotal: {total} batteries cached to {cache_root}/')
    return total


# ============================================================
# PyTorch Dataset
# ============================================================

class FeatureDataset(Dataset):
    """
    PyTorch Dataset：加载缓存的电池特征数据

    用于训练时的数据加载。支持按电池级别索引和 padding。
    """

    def __init__(self, cache_dir: str = 'cached_features',
                  datasets: Optional[List[str]] = None,
                  battery_ids: Optional[List[str]] = None,
                  load_to_memory: bool = False):
        """
        Args:
            cache_dir: 缓存目录
            datasets: 只加载这些数据集（None=全部）
            battery_ids: 只加载这些电池（None=全部）
            load_to_memory: True=预加载到内存，False=按需加载
        """
        self.cache_dir = Path(cache_dir)
        self.load_to_memory = load_to_memory

        # 收集所有缓存文件
        self.cache_paths = []
        for ds_dir in sorted(self.cache_dir.iterdir()):
            if not ds_dir.is_dir():
                continue
            if datasets is not None and ds_dir.name not in datasets:
                continue
            for pt_file in sorted(ds_dir.glob('*.pt')):
                self.cache_paths.append((ds_dir.name, pt_file))

        # 过滤电池
        if battery_ids is not None:
            bid_set = set(battery_ids)
            self.cache_paths = [
                (ds, p) for ds, p in self.cache_paths
                if p.stem in bid_set
            ]

        # 可选预加载
        self._cache = {}
        if load_to_memory:
            for ds_name, pt_path in self.cache_paths:
                self._cache[pt_path.stem] = torch.load(pt_path)

    def __len__(self):
        return len(self.cache_paths)

    def __getitem__(self, idx):
        ds_name, pt_path = self.cache_paths[idx]
        bid = pt_path.stem

        if bid in self._cache:
            return self._cache[bid]

        return torch.load(pt_path)

    def get_battery_ids(self) -> List[str]:
        return [p.stem for _, p in self.cache_paths]

    def get_dataset_names(self) -> List[str]:
        return sorted(set(ds for ds, _ in self.cache_paths))


# ============================================================
# 训练用 DataLoader 构建
# ============================================================

def collate_batteries(batch: List[Dict]) -> Tuple[torch.Tensor, ...]:
    """
    Collate function：将不同循环数的电池 padding 到相同长度

    返回:
        phys_features: (B, max_L, 5)  — padded
        v_curves:      (B, max_L, 128) — padded
        capacities:    (B, max_L)      — padded（SOH标签）
        mask:          (B, max_L)      — True=有效
        last_valid_soh:(B,)            — 每个电池最后一个有效循环的SOH
    """
    # 找到最大长度
    max_L = max(d['features'].shape[0] for d in batch)
    B = len(batch)
    feat_dim = 5
    curve_len = 128

    phys = torch.zeros(B, max_L, feat_dim)
    vcur = torch.zeros(B, max_L, curve_len)
    caps = torch.zeros(B, max_L)
    mask = torch.zeros(B, max_L, dtype=torch.bool)
    last_valid_soh = torch.zeros(B)

    for i, d in enumerate(batch):
        L = d['features'].shape[0]
        valid = d['valid_mask']  # (L,)

        phys[i, :L] = d['features']
        vcur[i, :L] = d['v_curves']
        caps[i, :L] = d['capacities']
        mask[i, :L] = valid

        # 最后一个有效循环的 SOH
        valid_indices = torch.where(valid)[0]
        if len(valid_indices) > 0:
            last_valid_soh[i] = d['capacities'][valid_indices[-1]]

    return phys, vcur, caps, mask, last_valid_soh


def build_dataloaders(train_battery_ids: List[str],
                      val_battery_ids: List[str],
                      test_battery_ids: List[str],
                      cache_dir: str = 'cached_features',
                      batch_size: int = 32,
                      num_workers: int = 0) -> Tuple[torch.utils.data.DataLoader, ...]:
    """
    构建 train/val/test 三个 DataLoader

    Args:
        train/val/test_battery_ids: 电池ID列表
        cache_dir: 缓存目录
        batch_size: 批次大小
        num_workers: 数据加载线程数

    Returns:
        train_loader, val_loader, test_loader
    """
    from torch.utils.data import DataLoader

    train_ds = FeatureDataset(cache_dir, battery_ids=train_battery_ids)
    val_ds = FeatureDataset(cache_dir, battery_ids=val_battery_ids)
    test_ds = FeatureDataset(cache_dir, battery_ids=test_battery_ids)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               collate_fn=collate_batteries, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             collate_fn=collate_batteries, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              collate_fn=collate_batteries, num_workers=num_workers)

    return train_loader, val_loader, test_loader

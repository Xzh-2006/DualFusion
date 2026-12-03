"""
统一数据加载器 BatteryDataLoader
==================================
所有 18 个数据集共享相同的 pkl 结构（已验证），因此使用统一加载逻辑。

核心数据结构：
  BatteryData: 单个电池的完整数据
  CycleData:   单循环数据（含充放电阶段分割）

关键发现（来自阶段1）：
  - charge_capacity_in_Ah / discharge_capacity_in_Ah 不可靠（多为0）
  - 必须用电流积分法计算容量
  - 无 phase 字段，需从电流符号自动分割阶段
"""

import pickle
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
import warnings


# ============================================================
# 数据结构定义
# ============================================================

@dataclass
class CycleData:
    """单循环的完整时序数据"""
    cycle_number: int

    # 原始时序数据（numpy arrays）
    t: np.ndarray   # 时间 (秒)
    V: np.ndarray   # 电压 (V)
    I: np.ndarray   # 电流 (A)
    Qc: np.ndarray  # 充电容量累积 (Ah) — 来自原始字段
    Qd: np.ndarray  # 放电容量累积 (Ah) — 来自原始字段

    # 充放电阶段索引（由 phase_splitter 填充）
    chg_start: Optional[int] = None
    chg_end: Optional[int] = None
    rest1_start: Optional[int] = None
    rest1_end: Optional[int] = None
    dis_start: Optional[int] = None
    dis_end: Optional[int] = None
    rest2_start: Optional[int] = None
    rest2_end: Optional[int] = None

    # 计算得到的物理量
    q_dis: Optional[float] = None   # 放电容量 (Ah) — 电流积分
    q_chg: Optional[float] = None   # 充电容量 (Ah) — 电流积分

    # 原始元数据
    temperature: Optional[float] = None
    internal_resistance: Optional[float] = None


@dataclass
class BatteryData:
    """单个电池的完整数据"""
    battery_id: str
    dataset_name: str
    pkl_path: Path

    # 元数据
    cathode_material: Optional[str] = None
    anode_material: Optional[str] = None
    form_factor: Optional[str] = None
    nominal_capacity_Ah: Optional[float] = None
    max_voltage_V: Optional[float] = None
    min_voltage_V: Optional[float] = None

    # 协议
    charge_protocol: List[Dict] = field(default_factory=list)
    discharge_protocol: List[Dict] = field(default_factory=list)

    # 循环数据
    cycles: List[CycleData] = field(default_factory=list)

    @property
    def n_cycles(self) -> int:
        return len(self.cycles)

    @property
    def charge_rate_C(self) -> Optional[float]:
        for p in self.charge_protocol:
            if 'rate_in_C' in p and p['rate_in_C'] is not None:
                return p['rate_in_C']
        return None

    @property
    def discharge_rate_C(self) -> Optional[float]:
        for p in self.discharge_protocol:
            if 'rate_in_C' in p and p['rate_in_C'] is not None:
                return p['rate_in_C']
        return None


# ============================================================
# 阶段分割器
# ============================================================

def split_phases_by_current(I: np.ndarray,
                             threshold: float = 0.01,
                             min_segment_len: int = 5) -> List[Tuple[int, int, str]]:
    """
    通过电流符号自动分割充/放/静置阶段

    规则：
      I >  threshold → 充电 (C)
      I < -threshold → 放电 (D)
      |I| <= threshold → 静置 (R)

    返回：[(start_idx, end_idx, phase_label), ...]
    """
    labels = np.zeros(len(I), dtype=np.int8)
    labels[I > threshold] = 1   # C
    labels[I < -threshold] = 2  # D
    # |I| <= threshold → 0 (R)

    # 找到变化点
    transitions = np.where(np.diff(labels) != 0)[0]

    segments = []
    seg_start = 0
    for tr in transitions:
        seg_end = tr
        length = seg_end - seg_start + 1
        if length >= min_segment_len:
            phase = {0: 'R', 1: 'C', 2: 'D'}[labels[seg_start]]
            segments.append((seg_start, seg_end, phase))
        seg_start = tr + 1

    # 最后一段
    seg_end = len(I) - 1
    length = seg_end - seg_start + 1
    if length >= min_segment_len:
        phase = {0: 'R', 1: 'C', 2: 'D'}[labels[seg_start]]
        segments.append((seg_start, seg_end, phase))

    return segments


def assign_phases_to_cycle(cycle: CycleData, segments: List[Tuple[int, int, str]]):
    """
    将分割结果赋给 CycleData

    标准协议模式：C → R → D → R（一个完整循环）
    但实际数据可能从任意阶段开始。
    我们按顺序取：第一个 C、第一个（C之后的）R、第一个 D、第二个 R
    """
    c_seg = None
    r1_seg = None
    d_seg = None
    r2_seg = None

    for start, end, phase in segments:
        if phase == 'C' and c_seg is None:
            c_seg = (start, end)
        elif phase == 'D' and d_seg is None:
            d_seg = (start, end)
        elif phase == 'R':
            if d_seg is not None and r2_seg is None:
                r2_seg = (start, end)
            elif c_seg is not None and r1_seg is None:
                r1_seg = (start, end)
            elif r1_seg is None:
                r1_seg = (start, end)

    if c_seg:
        cycle.chg_start, cycle.chg_end = c_seg
    if r1_seg:
        cycle.rest1_start, cycle.rest1_end = r1_seg
    if d_seg:
        cycle.dis_start, cycle.dis_end = d_seg
    if r2_seg:
        cycle.rest2_start, cycle.rest2_end = r2_seg


# ============================================================
# 容量计算
# ============================================================

def compute_capacity_by_integration(I: np.ndarray, t: np.ndarray,
                                     mask: np.ndarray) -> float:
    """
    通过电流积分计算容量：Q = ∫|I| dt / 3600 → Ah

    Args:
        I: 电流数组 (A)
        t: 时间数组 (s)
        mask: bool 数组，标记目标阶段
    """
    if mask.sum() < 2:
        return np.nan
    I_seg = np.abs(I[mask])
    t_seg = t[mask]
    dt = np.diff(t_seg)
    I_avg = (I_seg[:-1] + I_seg[1:]) / 2
    return float(np.sum(I_avg * dt) / 3600.0)


def compute_cycle_capacities(cycle: CycleData):
    """计算单循环的充放电容量"""
    # 放电容量
    if cycle.dis_start is not None and cycle.dis_end is not None:
        dis_mask = np.zeros(len(cycle.I), dtype=bool)
        dis_mask[cycle.dis_start:cycle.dis_end + 1] = True
        cycle.q_dis = compute_capacity_by_integration(cycle.I, cycle.t, dis_mask)
    else:
        # 后备方案：直接用 I < -0.01
        dis_mask = cycle.I < -0.01
        cycle.q_dis = compute_capacity_by_integration(cycle.I, cycle.t, dis_mask)

    # 充电容量
    if cycle.chg_start is not None and cycle.chg_end is not None:
        chg_mask = np.zeros(len(cycle.I), dtype=bool)
        chg_mask[cycle.chg_start:cycle.chg_end + 1] = True
        cycle.q_chg = compute_capacity_by_integration(cycle.I, cycle.t, chg_mask)
    else:
        chg_mask = cycle.I > 0.01
        cycle.q_chg = compute_capacity_by_integration(cycle.I, cycle.t, chg_mask)


# ============================================================
# 主加载器
# ============================================================

class BatteryDataLoader:
    """统一电池数据加载器"""

    def __init__(self, phase_threshold: float = 0.01, min_segment_len: int = 5):
        self.threshold = phase_threshold
        self.min_segment_len = min_segment_len

    def load(self, pkl_path: Path) -> BatteryData:
        """
        加载单个电池的 pkl 文件

        Args:
            pkl_path: .pkl 文件路径

        Returns:
            BatteryData 对象，所有循环已完成阶段分割和容量计算
        """
        pkl_path = Path(pkl_path)

        with open(pkl_path, 'rb') as f:
            raw = pickle.load(f)

        battery = BatteryData(
            battery_id=raw.get('cell_id', pkl_path.stem),
            dataset_name=pkl_path.parent.name,
            pkl_path=pkl_path,
            cathode_material=str(raw.get('cathode_material', '')),
            anode_material=str(raw.get('anode_material', '')),
            form_factor=str(raw.get('form_factor', '')),
            nominal_capacity_Ah=raw.get('nominal_capacity_in_Ah'),
            max_voltage_V=raw.get('max_voltage_limit_in_V'),
            min_voltage_V=raw.get('min_voltage_limit_in_V'),
            charge_protocol=raw.get('charge_protocol', []),
            discharge_protocol=raw.get('discharge_protocol', []),
        )

        # 加载所有循环
        for raw_cycle in raw['cycle_data']:
            cycle = CycleData(
                cycle_number=raw_cycle['cycle_number'],
                t=np.array(raw_cycle['time_in_s'], dtype=np.float64),
                V=np.array(raw_cycle['voltage_in_V'], dtype=np.float32),
                I=np.array(raw_cycle['current_in_A'], dtype=np.float32),
                Qc=np.array(raw_cycle['charge_capacity_in_Ah'], dtype=np.float32),
                Qd=np.array(raw_cycle['discharge_capacity_in_Ah'], dtype=np.float32),
                temperature=raw_cycle.get('temperature_in_C'),
                internal_resistance=raw_cycle.get('internal_resistance_in_ohm'),
            )

            # 阶段分割
            segments = split_phases_by_current(
                cycle.I, threshold=self.threshold,
                min_segment_len=self.min_segment_len
            )
            assign_phases_to_cycle(cycle, segments)

            # 容量计算
            compute_cycle_capacities(cycle)

            battery.cycles.append(cycle)

        return battery

    def load_dataset(self, dataset_dir: Path) -> List[BatteryData]:
        """加载一个数据集目录下的所有电池"""
        batteries = []
        pkl_files = sorted(dataset_dir.glob('*.pkl'))
        for pkl_path in pkl_files:
            try:
                battery = self.load(pkl_path)
                batteries.append(battery)
            except Exception as e:
                print(f'  [WARNING] Failed to load {pkl_path.name}: {e}')
        return batteries

    def get_valid_cycles(self, battery: BatteryData,
                          min_discharge_points: int = 100) -> List[CycleData]:
        """
        获取有效循环（放电段足够长、容量计算成功）

        Args:
            battery: 电池数据
            min_discharge_points: 放电段最小采样点数

        Returns:
            有效的 CycleData 列表
        """
        valid = []
        for cycle in battery.cycles:
            # 检查放电段长度
            if cycle.dis_start is not None and cycle.dis_end is not None:
                dis_len = cycle.dis_end - cycle.dis_start + 1
                if dis_len >= min_discharge_points:
                    # 检查容量合理性
                    if cycle.q_dis is not None and not np.isnan(cycle.q_dis):
                        if cycle.q_dis > 0.01:  # 容量至少 10mAh
                            valid.append(cycle)
        return valid


# ============================================================
# 便捷函数
# ============================================================

def load_battery(pkl_path: str) -> BatteryData:
    """加载单个电池（字符串路径）"""
    loader = BatteryDataLoader()
    return loader.load(Path(pkl_path))


def list_all_batteries(data_root: str = 'dataset') -> List[Path]:
    """列出所有可用的 pkl 文件"""
    root = Path(data_root)
    SKIP = {'READMEs', 'Life labels', 'seen_unseen_labels'}
    all_pkls = []
    for ds_dir in sorted(root.iterdir()):
        if ds_dir.is_dir() and ds_dir.name not in SKIP:
            all_pkls.extend(sorted(ds_dir.glob('*.pkl')))
    return all_pkls

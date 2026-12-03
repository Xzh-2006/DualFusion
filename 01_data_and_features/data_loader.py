"""
Unified data loader: BatteryDataLoader
==================================
All 18 datasets share the same pkl structure (verified), so unified loading logic is used.

Core data structures:
  BatteryData: complete data of a single battery
  CycleData:   data of a single cycle (with charge/discharge phase segmentation)

Key findings (from stage 1):
  - charge_capacity_in_Ah / discharge_capacity_in_Ah are unreliable (mostly 0)
  - Capacity must be computed by current integration
  - There is no phase field; phases must be segmented automatically from the current sign
"""

import pickle
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
import warnings


# ============================================================
# Data structure definitions
# ============================================================

@dataclass
class CycleData:
    """Complete time-series data of a single cycle"""
    cycle_number: int

    # Raw time-series data (numpy arrays)
    t: np.ndarray   # Time (s)
    V: np.ndarray   # Voltage (V)
    I: np.ndarray   # Current (A)
    Qc: np.ndarray  # Cumulative charge capacity (Ah) — from the raw fields
    Qd: np.ndarray  # Cumulative discharge capacity (Ah) — from the raw fields

    # Charge/discharge phase indices (filled by the phase splitter)
    chg_start: Optional[int] = None
    chg_end: Optional[int] = None
    rest1_start: Optional[int] = None
    rest1_end: Optional[int] = None
    dis_start: Optional[int] = None
    dis_end: Optional[int] = None
    rest2_start: Optional[int] = None
    rest2_end: Optional[int] = None

    # Computed physical quantities
    q_dis: Optional[float] = None   # Discharge capacity (Ah) — current integration
    q_chg: Optional[float] = None   # Charge capacity (Ah) — current integration

    # Raw metadata
    temperature: Optional[float] = None
    internal_resistance: Optional[float] = None


@dataclass
class BatteryData:
    """Complete data of a single battery"""
    battery_id: str
    dataset_name: str
    pkl_path: Path

    # Metadata
    cathode_material: Optional[str] = None
    anode_material: Optional[str] = None
    form_factor: Optional[str] = None
    nominal_capacity_Ah: Optional[float] = None
    max_voltage_V: Optional[float] = None
    min_voltage_V: Optional[float] = None

    # Protocols
    charge_protocol: List[Dict] = field(default_factory=list)
    discharge_protocol: List[Dict] = field(default_factory=list)

    # Cycle data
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
# Phase splitter
# ============================================================

def split_phases_by_current(I: np.ndarray,
                             threshold: float = 0.01,
                             min_segment_len: int = 5) -> List[Tuple[int, int, str]]:
    """
    Automatically segment charge/discharge/rest phases by the current sign

    Rules:
      I >  threshold → charge (C)
      I < -threshold → discharge (D)
      |I| <= threshold → rest (R)

    Returns: [(start_idx, end_idx, phase_label), ...]
    """
    labels = np.zeros(len(I), dtype=np.int8)
    labels[I > threshold] = 1   # C
    labels[I < -threshold] = 2  # D
    # |I| <= threshold → 0 (R)

    # Find the change points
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

    # Last segment
    seg_end = len(I) - 1
    length = seg_end - seg_start + 1
    if length >= min_segment_len:
        phase = {0: 'R', 1: 'C', 2: 'D'}[labels[seg_start]]
        segments.append((seg_start, seg_end, phase))

    return segments


def assign_phases_to_cycle(cycle: CycleData, segments: List[Tuple[int, int, str]]):
    """
    Assign the segmentation result to a CycleData

    Standard protocol pattern: C → R → D → R (one full cycle)
    However, actual data may start from any phase.
    We take them in order: the first C, the first R (after C), the first D, and the second R.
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
# Capacity computation
# ============================================================

def compute_capacity_by_integration(I: np.ndarray, t: np.ndarray,
                                     mask: np.ndarray) -> float:
    """
    Compute capacity by current integration: Q = ∫|I| dt / 3600 → Ah

    Args:
        I: current array (A)
        t: time array (s)
        mask: boolean array marking the target phase
    """
    if mask.sum() < 2:
        return np.nan
    I_seg = np.abs(I[mask])
    t_seg = t[mask]
    dt = np.diff(t_seg)
    I_avg = (I_seg[:-1] + I_seg[1:]) / 2
    return float(np.sum(I_avg * dt) / 3600.0)


def compute_cycle_capacities(cycle: CycleData):
    """Compute the charge and discharge capacities of a single cycle"""
    # Discharge capacity
    if cycle.dis_start is not None and cycle.dis_end is not None:
        dis_mask = np.zeros(len(cycle.I), dtype=bool)
        dis_mask[cycle.dis_start:cycle.dis_end + 1] = True
        cycle.q_dis = compute_capacity_by_integration(cycle.I, cycle.t, dis_mask)
    else:
        # Fallback: use I < -0.01 directly
        dis_mask = cycle.I < -0.01
        cycle.q_dis = compute_capacity_by_integration(cycle.I, cycle.t, dis_mask)

    # Charge capacity
    if cycle.chg_start is not None and cycle.chg_end is not None:
        chg_mask = np.zeros(len(cycle.I), dtype=bool)
        chg_mask[cycle.chg_start:cycle.chg_end + 1] = True
        cycle.q_chg = compute_capacity_by_integration(cycle.I, cycle.t, chg_mask)
    else:
        chg_mask = cycle.I > 0.01
        cycle.q_chg = compute_capacity_by_integration(cycle.I, cycle.t, chg_mask)


# ============================================================
# Main loader
# ============================================================

class BatteryDataLoader:
    """Unified battery data loader"""

    def __init__(self, phase_threshold: float = 0.01, min_segment_len: int = 5):
        self.threshold = phase_threshold
        self.min_segment_len = min_segment_len

    def load(self, pkl_path: Path) -> BatteryData:
        """
        Load the pkl file of a single battery

        Args:
            pkl_path: path of the .pkl file

        Returns:
            BatteryData object with phase segmentation and capacity computation completed for all cycles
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

        # Load all cycles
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

            # Phase segmentation
            segments = split_phases_by_current(
                cycle.I, threshold=self.threshold,
                min_segment_len=self.min_segment_len
            )
            assign_phases_to_cycle(cycle, segments)

            # Capacity computation
            compute_cycle_capacities(cycle)

            battery.cycles.append(cycle)

        return battery

    def load_dataset(self, dataset_dir: Path) -> List[BatteryData]:
        """Load all batteries under a dataset directory"""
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
        Get valid cycles (discharge segment long enough and capacity computed successfully)

        Args:
            battery: battery data
            min_discharge_points: minimum number of samples in the discharge segment

        Returns:
            List of valid CycleData objects
        """
        valid = []
        for cycle in battery.cycles:
            # Check the discharge segment length
            if cycle.dis_start is not None and cycle.dis_end is not None:
                dis_len = cycle.dis_end - cycle.dis_start + 1
                if dis_len >= min_discharge_points:
                    # Check the plausibility of the capacity
                    if cycle.q_dis is not None and not np.isnan(cycle.q_dis):
                        if cycle.q_dis > 0.01:  # capacity of at least 10 mAh
                            valid.append(cycle)
        return valid


# ============================================================
# Convenience functions
# ============================================================

def load_battery(pkl_path: str) -> BatteryData:
    """Load a single battery (string path)"""
    loader = BatteryDataLoader()
    return loader.load(Path(pkl_path))


def list_all_batteries(data_root: str = 'dataset') -> List[Path]:
    """List all available pkl files"""
    root = Path(data_root)
    SKIP = {'READMEs', 'Life labels', 'seen_unseen_labels'}
    all_pkls = []
    for ds_dir in sorted(root.iterdir()):
        if ds_dir.is_dir() and ds_dir.name not in SKIP:
            all_pkls.extend(sorted(ds_dir.glob('*.pkl')))
    return all_pkls

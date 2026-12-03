# -*- coding: utf-8 -*-
"""
Chemistry-specific feature extraction configuration (revised, 2026-10-15)
- Voltage windows are set per chemistry/data source (based on measured dV/dt and dQ/dV binning)
- R plausibility ranges are set per battery specification
- Current phase threshold: ampere-level currents keep the original 0.01A (fully consistent with the old version, ensuring regression);
  milliampere-level currents are scaled relative to their own magnitude
"""
import numpy as np

# Voltage windows: plateau=(lo,hi), end=upper bound of the end voltage, ica=(lo,hi)
PROFILES = {
    # Conventional lithium-ion NMC (original window, unchanged): covers XJTU/CALCE/Tongji/Stanford/ISU_ILCC/HNEI, etc.
    'nmc': dict(plateau=(3.60, 4.00), end=3.20, ica=(3.50, 3.80), r_range=(5, 500)),
    # LFP (HUST/MATR): measured flattest regions HUST[3.20,3.25], MATR[3.10,3.15]; dQ/dV peak [3.1,3.2]
    'lfp': dict(plateau=(3.10, 3.25), end=3.00, ica=(3.05, 3.35), r_range=(5, 500)),
    # Some RWTH cycles (3.5–3.9V): the original window is unreachable; set from the measured discharge segment 3.50–3.67V
    'rwth': dict(plateau=(3.60, 3.75), end=3.55, ica=(3.50, 3.75), r_range=(5, 500)),
    # Aqueous zinc-ion (0.8–1.8V): measured flattest region [1.4,1.5]; dQ/dV has no sharp peak (slope-like curve),
    # take the maximum over [1.25,1.55]; this must be stated faithfully in the paper
    'zn': dict(plateau=(1.35, 1.55), end=1.00, ica=(1.25, 1.55), r_range=(100, 500000)),
    # CALB industrial large cells: measured internal resistance ~2–3 mΩ; the original lower bound of [5,500] is too high
    'calb': dict(plateau=(3.60, 4.00), end=3.20, ica=(3.50, 3.80), r_range=(0.5, 50)),
    # Sodium-ion: the original windows for the A/B features are usable; the R range is relaxed (short rest segment, single-point approximation)
    'naion': dict(plateau=(3.60, 4.00), end=3.20, ica=(3.50, 3.80), r_range=(0.5, 500)),
}

# Data source → profile mapping (the 4 benchmark datasets of the paper)
SOURCE_PROFILE = {
    'HUST': 'lfp', 'MATR': 'lfp',
    'RWTH': 'rwth',
    'ZN-coin': 'zn',
    'CALB': 'calb',
    'NA-ion': 'naion',
    # The remaining 11 lithium-ion sources (incl. SNL) use the default nmc profile; SNL is handled separately
}


def get_profile(name):
    return PROFILES.get(name, PROFILES['nmc'])


def current_threshold(I, base=0.01, rel=0.05, floor=1e-6):
    """
    Current threshold for phase determination:
    - Ampere-level current (p99|I| >= base): return base (0.01A), fully consistent with the old version
    - Milliampere-level current: scaled relative to its own magnitude, max(p99*rel, floor)
    """
    if len(I) == 0:
        return base
    p99 = float(np.percentile(np.abs(I), 99))
    if p99 >= base:
        return base
    return max(p99 * rel, floor)

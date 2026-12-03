"""
Pre-extract ABC physical features for every cycle of all MIX_large batteries
Output: cached_features/abc/{battery_id}.npy — shape (n_cycles, 5)
ABC 5-dimensional: [IR_drop, dVdt_plateau_mean, dVdt_end_peak, ICA_peak, R]
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent.parent))
import os, pickle, numpy as np, torch, gc
from data_loader import BatteryDataLoader
from feature_extraction.dvdt import extract_dvdt
from feature_extraction.dqdv import extract_dqdv
from feature_extraction.resistance import extract_resistance

def extract_abc_one_cycle(cycle, step=5, N=5):
    """Extract the ABC features (5-dimensional) of a single cycle"""
    try:
        # Feature A: dV/dt
        dvdt = extract_dvdt(cycle, step=step)
        ir_drop = dvdt.get('ir_drop', 0.0) or 0.0
        plateau = dvdt.get('dvdt_plateau_mean', 0.0) or 0.0
        end_peak = dvdt.get('dvdt_end_peak', 0.0) or 0.0

        # Feature B: dQ/dV (ICA)
        dqdv = extract_dqdv(cycle, step=step)
        ica_peak = dqdv.get('ica_peak', 0.0) or 0.0

        # Feature C: R
        R = extract_resistance(cycle, N=N)
        if R is None or np.isnan(R):
            R = 0.0

        return np.array([ir_drop, plateau, end_peak, ica_peak, R], dtype=np.float32)
    except Exception:
        return np.zeros(5, dtype=np.float32)

def main():
    ALL_DS = ['XJTU', 'HUST', 'MATR', 'Stanford', 'RWTH', 'CALCE', 'HNEI', 'SNL',
              'MICH', 'MICH_EXP', 'Tongji', 'ISU_ILCC', 'UL_PUR']

    os.makedirs('cached_features/abc', exist_ok=True)
    loader = BatteryDataLoader()
    dataset_root = Path('d:/workspace/baseline/dataset')

    total_cycles = 0
    total_batteries = 0

    for ds_name in ALL_DS:
        ds_dir = dataset_root / ds_name
        if not ds_dir.exists():
            print(f'SKIP {ds_name}: not found')
            continue

        pkl_files = sorted(ds_dir.glob('*.pkl'))
        print(f'{ds_name}: {len(pkl_files)} files...', end=' ', flush=True)

        n_done = 0
        for pkl_path in pkl_files:
            bid = pkl_path.stem
            out_path = f'cached_features/abc/{bid}.npy'

            if os.path.exists(out_path):
                n_done += 1
                continue

            try:
                battery = loader.load(pkl_path)
                n_cycles = len(battery.cycles)
                abc_features = np.zeros((n_cycles, 5), dtype=np.float32)

                for ci, cycle in enumerate(battery.cycles):
                    abc_features[ci] = extract_abc_one_cycle(cycle, step=5, N=5)

                np.save(out_path, abc_features)
                n_done += 1
                total_cycles += n_cycles
            except Exception as e:
                pass  # skip problematic files

        total_batteries += n_done
        print(f'{n_done} cached')

    print(f'\nTotal: {total_batteries} batteries, {total_cycles} cycles')
    print('Saved to cached_features/abc/')

if __name__ == '__main__':
    main()

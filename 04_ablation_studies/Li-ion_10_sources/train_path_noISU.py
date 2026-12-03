# -*- coding: utf-8 -*-
"""
11.17 Supplementary experiment — path-ablation training (10-source protocol: excluding ISU_ILCC + MICH_EXP, 359-cell pool, 8 runs)
=====================================================================
Rule: training hyperparameters match Section 5 of the paper (10.15 feature-fix version abc_v2) verbatim;
the only changes = remove the two sources from the split + isolate the output directory (checkpoints_11_17_no2src_abl).

Matrix: ABC features fixed, injection path embed/late x 4 models
  CPMLP li2+PN / CPGRU new without PN / CPLSTM new+PN / CPTransformer li2+PN
  tag=ABCV2_EMB / ABCV2_LATE, single seed s42, 100-epoch cap, val-MAPE inverse-transform early stop 10/10.
  (Dual-path DualFusion reuses the 11.17 main-experiment T2 weights; pure baselines reuse 11.17 T3; nothing is retrained.)

Before each run starts, assert: new checkpoint directory name == the old 12-source directory of the same name.
--check-only validates without training.
"""
import sys, os, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exclude_isuilcc_michexp  # split patch (359/114/112)

spec = importlib.util.spec_from_file_location(
    'train_phys_final',
    os.path.join(HERE, '..', '..', '03_main_experiments', 'train_phys_final.py'))
tpf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tpf)

NEW_ROOT = 'd:/workspace/batterylife/checkpoints_11_17_no2src_abl'
OLD_ROOT = 'd:/workspace/batterylife/checkpoints_phys_final_abcv2'

# (model, family, phys_norm) — matches the Section 5 Li-ion configuration verbatim
CONFIGS = [
    ('CPMLP',         'li2', True),
    ('CPGRU',         'new', False),
    ('CPLSTM',        'new', True),
    ('CPTransformer', 'li2', True),
]
PATHS = [('embed', 'ABCV2_EMB'), ('late', 'ABCV2_LATE')]
EPOCHS = 100


def expected_dir(base, path, tag, family, pn):
    probe = tpf.build_args('MIX_large', base, 'ABC', 42, family=family,
                           fusion='dual', phys_hidden=16, fusion_path=path)
    d = tpf.get_ckpt_dir(probe, 'MIX_large', base, 'ABC', 42, select='mape',
                         family=family)
    if pn:
        d += '_PN'
    d += f'_T{tag}'
    return d


def check_all():
    ok = True
    print('=' * 70)
    print('T1 consistency check: new directory names vs. old 12-source directories of the same name (training starts only if they match verbatim)')
    print('=' * 70)
    for base, family, pn in CONFIGS:
        for path, tag in PATHS:
            name = os.path.basename(expected_dir(base, path, tag, family, pn))
            old_dir = os.path.join(OLD_ROOT, name)
            exists = os.path.exists(os.path.join(old_dir, 'pytorch_model.bin'))
            ref = None
            if exists:
                try:
                    import json
                    h = json.load(open(os.path.join(old_dir, 'history.json'),
                                       encoding='utf-8'))
                    ref = min(e['val_mape'] for e in h)
                except Exception:
                    ref = None
            mark = 'OK' if exists else '!! MISSING'
            print(f'  [{mark}] {name[:66]}')
            if ref is not None:
                print(f'          old-12src best_val_mape={ref:.4f}')
            ok = ok and exists
    print('=' * 70)
    print('ALL OK' if ok else 'CHECK FAILED')
    return ok


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-only', action='store_true')
    args_ap = ap.parse_args()

    if not check_all():
        sys.exit(1)
    if args_ap.check_only:
        return

    tpf.CKPT_ROOT = NEW_ROOT
    print(f'\nOutput root: {NEW_ROOT} (isolated from the old 12-source outputs)\n', flush=True)
    for base, family, pn in CONFIGS:
        for path, tag in PATHS:
            tpf.train_one('MIX_large', base, 'ABC', 42, epochs=EPOCHS,
                          select='mape', phys_norm=pn, warmup=0, family=family,
                          fusion='dual', phys_hidden=16, tag=tag,
                          fusion_path=path)
    print('\nT3 path-ablation training finished (8 runs).', flush=True)


if __name__ == '__main__':
    main()

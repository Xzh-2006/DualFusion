# -*- coding: utf-8 -*-
"""
11.17 Experiment T2 -- retraining the 4 DualFusion models (10-source setup: excluding ISU_ILCC + MICH_EXP)
=====================================================================
Iron rule: training parameters are character-for-character identical to the paper
(checkpoints_phys_final_abcv2); the only changes = drop two sources from the split
+ isolate the output directory (checkpoints_11_17_no2src). Before each model run,
assert: new config directory name == old abc_v2 directory name
(name = all hyperparameters + family + PN + tag).
"""
import sys, os, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exclude_isuilcc_michexp  # data-split patch (359/114/112)

spec = importlib.util.spec_from_file_location(
    'train_phys_final',
    os.path.join(HERE, '..', '..', '03_main_experiments', 'train_phys_final.py'))
tpf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tpf)

tpf.CKPT_ROOT = 'd:/workspace/batterylife/checkpoints_11_17_no2src'
OLD_ROOT = 'd:/workspace/batterylife/checkpoints_phys_final_abcv2'

CONFIGS = [
    ('CPMLP',         'li2', True),
    ('CPGRU',         'new', False),
    ('CPLSTM',        'new', True),
    ('CPTransformer', 'li2', True),
]

REF_VAL = {'CPMLP': 0.1430, 'CPGRU': 0.1595, 'CPLSTM': 0.1440, 'CPTransformer': 0.1253}

for base, family, pn in CONFIGS:
    probe = tpf.build_args('MIX_large', base, 'ABC', 42, family=family,
                           fusion='dual', phys_hidden=16, fusion_path='both')
    new_dir = tpf.get_ckpt_dir(probe, 'MIX_large', base, 'ABC', 42, select='mape', family=family)
    if pn:
        new_dir += '_PN'
    new_dir += '_TABCV2'
    old_name = None
    for d in os.listdir(OLD_ROOT):
        if (d.startswith(f'{base}_Dual+ABC') and 'MIX_large' in d and 's42' in d
                and not any(x in d for x in ('CONCAT', '_EMB', '_LATE'))):
            old_name = d
            break
    assert old_name is not None, f'old checkpoint not found: {base}'
    assert os.path.basename(new_dir) == old_name, \
        f'config mismatch! new {os.path.basename(new_dir)} vs old {old_name}'
    print(f'[check OK] {base}: config identical to paper weights | 11-source val baseline {REF_VAL[base]:.4f} '
          f'| output {os.path.basename(new_dir)}', flush=True)
    tpf.train_one('MIX_large', base, 'ABC', 42, epochs=100, select='mape',
                  phys_norm=pn, warmup=0, family=family, fusion='dual',
                  phys_hidden=16, tag='ABCV2', fusion_path='both')
print('\nT2: all training runs finished.', flush=True)

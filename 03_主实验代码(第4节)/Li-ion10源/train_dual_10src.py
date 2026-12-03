# -*- coding: utf-8 -*-
"""
11.17 实验 T2 —— DualFusion 4 模型重训（10 源口径：剔除 ISU_ILCC + MICH_EXP）
=====================================================================
铁律：训练参数与论文（checkpoints_phys_final_abcv2）逐字一致，
唯一改动 = 划分去掉两个源 + 输出目录隔离（checkpoints_11_17_no2src）。
每模型开跑前断言：新配置目录名 == 旧 abc_v2 目录名（名字=全部超参+族系+PN+tag）。
"""
import sys, os, importlib.util

BASE = 'd:/workspace/batterylife/总结/Li-ion各源的补充实验11.17'
sys.path.insert(0, os.path.join(BASE, '代码'))
import exclude_isuilcc_michexp  # 划分补丁（359/114/112）

spec = importlib.util.spec_from_file_location(
    'train_phys_final',
    'd:/workspace/our model/10.15/特征修复的实验/运行管线修改/train_phys_final.py')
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
    assert old_name is not None, f'未找到旧权重: {base}'
    assert os.path.basename(new_dir) == old_name, \
        f'配置不一致! 新 {os.path.basename(new_dir)} vs 旧 {old_name}'
    print(f'[check OK] {base}: 配置与论文权重逐字一致 | 11源版 val 基准 {REF_VAL[base]:.4f} '
          f'| 输出 {os.path.basename(new_dir)}', flush=True)
    tpf.train_one('MIX_large', base, 'ABC', 42, epochs=100, select='mape',
                  phys_norm=pn, warmup=0, family=family, fusion='dual',
                  phys_hidden=16, tag='ABCV2', fusion_path='both')
print('\nT2 全部训练结束。', flush=True)

# -*- coding: utf-8 -*-
"""
11.17 补充实验 —— 特征消融训练（10 源口径：剔 ISU_ILCC + MICH_EXP，359 池，12 runs）
=====================================================================
铁律：训练参数与论文第五节（10.15 特征修复版 abc_v2）逐字一致，
唯一改动 = 划分去掉两个源 + 输出目录隔离（checkpoints_11_17_no2src_abl）。

矩阵：单特征 A/B/C × 4 模型（DualFusion 双路径固定）
  CPMLP li2+PN / CPGRU new 无PN / CPLSTM new+PN / CPTransformer li2+PN
  tag=ABCV2，s42 单种子，100 轮上限（论文第五节口径），val-MAPE 逆变换早停 10/10。

每 run 开跑前断言：新 checkpoint 目录名 == 旧 12 源同名目录
（checkpoints_phys_final_abcv2，名字由全部超参+族系+PN+tag 拼成，
名字相同 = 配置逐字一致）。--check-only 只校验不开训。
"""
import sys, os, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exclude_isuilcc_michexp  # 划分补丁（359/114/112）

spec = importlib.util.spec_from_file_location(
    'train_phys_final',
    'd:/workspace/our model/10.15/特征修复的实验/运行管线修改/train_phys_final.py')
tpf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tpf)

NEW_ROOT = 'd:/workspace/batterylife/checkpoints_11_17_no2src_abl'
OLD_ROOT = 'd:/workspace/batterylife/checkpoints_phys_final_abcv2'

# (模型, 族系, phys_norm) —— 与论文第五节 Li-ion 配置逐字对应
CONFIGS = [
    ('CPMLP',         'li2', True),
    ('CPGRU',         'new', False),
    ('CPLSTM',        'new', True),
    ('CPTransformer', 'li2', True),
]
FEATS = ['A', 'B', 'C']
TAG = 'ABCV2'
EPOCHS = 100  # 论文第五节口径：所有组合 100 轮上限（早停 10/10）


def expected_dir(base, feat, family, pn):
    probe = tpf.build_args('MIX_large', base, feat, 42, family=family,
                           fusion='dual', phys_hidden=16, fusion_path='both')
    d = tpf.get_ckpt_dir(probe, 'MIX_large', base, feat, 42, select='mape',
                         family=family)
    if pn:
        d += '_PN'
    d += f'_T{TAG}'
    return d


def check_all():
    ok = True
    print('=' * 70)
    print('T1 一致性校验：新目录名 vs 旧 12 源同名目录（逐字一致才开训）')
    print('=' * 70)
    for base, family, pn in CONFIGS:
        for feat in FEATS:
            name = os.path.basename(expected_dir(base, feat, family, pn))
            old_dir = os.path.join(OLD_ROOT, name)
            exists = os.path.exists(os.path.join(old_dir, 'pytorch_model.bin'))
            # 旧 12 源 val 基准（sanity 参考）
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
                print(f'          旧12源 best_val_mape={ref:.4f}')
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
    print(f'\n输出根目录: {NEW_ROOT}（与 12 源旧产物隔离）\n', flush=True)
    for base, family, pn in CONFIGS:
        for feat in FEATS:
            tpf.train_one('MIX_large', base, feat, 42, epochs=EPOCHS,
                          select='mape', phys_norm=pn, warmup=0, family=family,
                          fusion='dual', phys_hidden=16, tag=TAG,
                          fusion_path='both')
    print('\nT2 特征消融训练全部结束（12 runs）。', flush=True)


if __name__ == '__main__':
    main()

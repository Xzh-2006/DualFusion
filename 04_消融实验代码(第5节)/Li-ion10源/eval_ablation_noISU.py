# -*- coding: utf-8 -*-
"""
11.17 补充实验 —— 数据集级评估（10 源口径：剔 ISU_ILCC + MICH_EXP，测试 112 文件）
=====================================================================
与论文第五节的评估代码（10.15 eval_phys_final_abcv2.py）同一模块、同一协议：
N=100 逐循环池化 MAPE、标签 scaler 逆变换、s42；唯一改动：
  1) 导入 exclude_isuilcc_michexp（MIX_large test 划分去掉两个源）
  2) CKPT_ROOT / OUT_DIR 由命令行指定
  3) 三个族系组（li2+PN / new+PN / new 无PN）分目录输出，避免 summary CSV 覆盖

用法：
  python eval_ablation_noISU.py --root d:/workspace/batterylife/checkpoints_11_17_no2src_abl \
      --rootkey newabl --tag ABCV2
  python eval_ablation_noISU.py --root d:/workspace/batterylife/checkpoints_11_17_no2src \
      --rootkey dual1117 --tag ABCV2

输出：<本文件夹>/../结果/eval_csv/<rootkey>_<tag>/<li2pn|newpn|newnopn>/
  per-cycle CSV + summary_vs_paper_*.csv（MAPE 对比论文基线，仅作参考）
"""
import sys, os, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exclude_isuilcc_michexp  # 划分补丁（测试划分 → 112 文件）

spec = importlib.util.spec_from_file_location(
    'eval_phys_final_abcv2',
    'd:/workspace/our model/10.15/特征修复的实验/运行管线修改/eval_phys_final_abcv2.py')
em = importlib.util.module_from_spec(spec)
spec.loader.exec_module(em)

# (输出子目录名, 参数) —— 族系分组与论文第五节 Li-ion 评估逐字对应
GROUPS = [
    ('li2pn',    dict(phys_norm=True,  family='li2')),   # CPMLP + CPTransformer
    ('newpn',    dict(phys_norm=True,  family='new')),   # CPLSTM
    ('newnopn',  dict(phys_norm=False, family='new')),   # CPGRU
]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--rootkey', required=True)
    ap.add_argument('--tag', required=True)
    args_ap = ap.parse_args()

    base_out = os.path.abspath(os.path.join(HERE, '..', '结果', 'eval_csv',
                                            f'{args_ap.rootkey}_{args_ap.tag}'))
    em.CKPT_ROOT = args_ap.root
    print(f'\n===== 评估: root={args_ap.root} tag={args_ap.tag} =====', flush=True)
    print(f'测试划分已剔除 ISU_ILCC + MICH_EXP（112 文件）；输出 → {base_out}', flush=True)

    for out_sub, kw in GROUPS:
        em.OUT_DIR = os.path.join(base_out, out_sub)
        argv = ['eval', '--datasets', 'MIX_large', '--seeds', '42',
                '--fusion', 'dual', '--tag', args_ap.tag, '--family', kw['family']]
        if kw['phys_norm']:
            argv.append('--phys_norm')
        sys.argv = argv
        print(f'\n----- group {out_sub}: {argv[1:]} -----', flush=True)
        em.main()
    print('\n评估全部结束。', flush=True)


if __name__ == '__main__':
    main()

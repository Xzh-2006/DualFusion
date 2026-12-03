# -*- coding: utf-8 -*-
"""
11.17 Supplementary experiment — dataset-level evaluation (10-source protocol: excluding ISU_ILCC + MICH_EXP, 112 test files)
=====================================================================
Same module and protocol as the Section 5 evaluation script (10.15 eval_phys_final_abcv2.py):
N=100 per-cycle pooled MAPE, label-scaler inverse transform, s42; the only changes:
  1) import exclude_isuilcc_michexp (removes the two sources from the MIX_large test split)
  2) CKPT_ROOT / OUT_DIR are set from the command line
  3) the three family groups (li2+PN / new+PN / new without PN) write to separate output directories to avoid overwriting the summary CSV

Usage:
  python eval_ablation_noISU.py --root d:/workspace/batterylife/checkpoints_11_17_no2src_abl \
      --rootkey newabl --tag ABCV2
  python eval_ablation_noISU.py --root d:/workspace/batterylife/checkpoints_11_17_no2src \
      --rootkey dual1117 --tag ABCV2

Output: <this folder>/../results/eval_csv/<rootkey>_<tag>/<li2pn|newpn|newnopn>/
  per-cycle CSV + summary_vs_paper_*.csv (MAPE vs. paper baselines, for reference only)
"""
import sys, os, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exclude_isuilcc_michexp  # split patch (test split -> 112 files)

spec = importlib.util.spec_from_file_location(
    'eval_phys_final_abcv2',
    os.path.join(HERE, '..', '..', '03_main_experiments', 'eval_phys_final_abcv2.py'))
em = importlib.util.module_from_spec(spec)
spec.loader.exec_module(em)

# (output subdirectory name, args) — family groups matching the Section 5 Li-ion evaluation verbatim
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

    base_out = os.path.abspath(os.path.join(HERE, '..', 'results', 'eval_csv',
                                            f'{args_ap.rootkey}_{args_ap.tag}'))
    em.CKPT_ROOT = args_ap.root
    print(f'\n===== Evaluation: root={args_ap.root} tag={args_ap.tag} =====', flush=True)
    print(f'Test split excludes ISU_ILCC + MICH_EXP (112 files); output -> {base_out}', flush=True)

    for out_sub, kw in GROUPS:
        em.OUT_DIR = os.path.join(base_out, out_sub)
        argv = ['eval', '--datasets', 'MIX_large', '--seeds', '42',
                '--fusion', 'dual', '--tag', args_ap.tag, '--family', kw['family']]
        if kw['phys_norm']:
            argv.append('--phys_norm')
        sys.argv = argv
        print(f'\n----- group {out_sub}: {argv[1:]} -----', flush=True)
        em.main()
    print('\nEvaluation finished.', flush=True)


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
"""
11.17 Experiment T4 -- per-source evaluation of the DualFusion models (10-source setup)
=====================================================================
Line-by-line identical to 11.12 eval_dual_noISU.py (N=100, inference only,
official test split, only batteries with exactly 100 valid cycles, s42),
with the only changes:
  1) patch -> exclude_isuilcc_michexp
  2) checkpoint root -> checkpoints_11_17_no2src
  3) source list = 10 sources (no ISU_ILCC, no MICH_EXP)
  4) output -> this experiment's data-records folder
"""
import sys, os, json, glob, joblib
import numpy as np
import torch
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = 'd:/workspace/batterylife/总结/Li-ion_10_sources_supplement'
sys.path.insert(0, HERE)
import exclude_isuilcc_michexp  # data-split patch

sys.path.insert(0, 'd:/workspace/baseline/BatteryLife')
os.chdir('d:/workspace/baseline/BatteryLife')
from data_provider.data_loader import Dataset_original, my_collate_fn_baseline
from data_provider import data_split_recorder as _sr
from torch.utils.data import DataLoader

CKPT = 'd:/workspace/batterylife/checkpoints_11_17_no2src'
DEVICE = torch.device('cuda')
ET = 100
OUT = os.path.join(BASE, 'data_records')

MODELS = ['CPMLP', 'CPGRU', 'CPLSTM', 'CPTransformer']
SRCS = ['XJTU', 'HUST', 'MATR', 'Stanford', 'RWTH', 'CALCE', 'HNEI', 'SNL',
        'MICH', 'Tongji', 'UL_PUR']


def find_ckpt(mname):
    pat = f'{mname}_Dual+ABC_sl1_*_datasetMIX_large_*_s42-{mname}_Dual_Final*TABCV2'
    hits = [h for h in glob.glob(os.path.join(CKPT, pat)) if os.path.exists(os.path.join(h, 'pytorch_model.bin'))]
    assert hits, pat
    return hits[0]


def load_ours(mname):
    import importlib
    ckpt = find_ckpt(mname)
    d = json.load(open(os.path.join(ckpt, 'args.json')))
    args = SimpleNamespace(**d)
    args.num_workers = 0
    args.early_cycle_threshold = ET
    args.root_path = 'd:/workspace/baseline/dataset'
    model = importlib.import_module(f'models.{mname}_Dual').Model(args).float().to(DEVICE)
    sd = torch.load(os.path.join(ckpt, 'pytorch_model.bin'), map_location=DEVICE, weights_only=False)
    model.load_state_dict(sd['model_state_dict'], strict=False)
    model.eval()
    ls = joblib.load(os.path.join(ckpt, 'label_scaler'))
    pstats = None
    sp = os.path.join(ckpt, 'phys_stats.npz')
    if os.path.exists(sp):
        z = np.load(sp)
        pstats = (torch.from_numpy(z['mean']).float().to(DEVICE),
                  torch.from_numpy(z['std']).float().to(DEVICE))
    return model, args, ls, pstats


def eval_one_battery(model, args, ls, pstats, file_name):
    _sr.split_recorder.MIX_large_test_files = [file_name]
    try:
        ds = Dataset_original(args, 'test', label_scaler=ls, eval_cycle_min=1, eval_cycle_max=ET)
    except ValueError:
        return None
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0, collate_fn=my_collate_fn_baseline)
    preds, truths = [], []
    with torch.no_grad():
        for batch in dl:
            bd = list(batch)
            x = bd[0].float().to(DEVICE)
            mk = bd[1].float().to(DEVICE)
            phys = bd[7].float().to(DEVICE) if len(bd) > 7 and bd[7] is not None else None
            if phys is not None and pstats is not None:
                phys = (phys - pstats[0]) / pstats[1]
            out = model(x, mk, phys_features=phys).squeeze(-1).cpu().numpy()
            cc = mk.sum(dim=1).cpu().numpy().astype(int)
            for i in range(len(out)):
                if int(cc[i]) == ET:
                    preds.append(float(out[i]))
                    truths.append(float(np.asarray(bd[2]).ravel()[i]))
    if not preds:
        return None
    p = ls.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
    t = ls.inverse_transform(np.array(truths).reshape(-1, 1)).flatten()
    return p[0], t[0]


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for mname in MODELS:
        model, args, ls, pstats = load_ours(mname)
        print(f'== {mname}', flush=True)
        for src in SRCS:
            files = getattr(_sr.split_recorder, f'{src}_test_files')
            for f in files:
                out = eval_one_battery(model, args, ls, pstats, f)
                if out is None:
                    continue
                p, t = out
                rows.append(dict(model=mname, source=src, battery=f,
                                 pred=round(float(p), 1), true=round(float(t), 1),
                                 ape=round(abs(p - t) / t, 4)))
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'per_cell_N100.csv'), index=False, encoding='utf-8-sig')
    agg = df.groupby('source').agg(
        num_cells=('battery', 'size'),
        mean_APE=('ape', 'mean'),
        best_APE=('ape', 'min'),
        worst_APE=('ape', 'max'),
        median_APE=('ape', 'median')).round(4)
    agg = agg.sort_values('mean_APE', ascending=False)
    agg.to_csv(os.path.join(OUT, 'per_source_summary_N100.csv'), encoding='utf-8-sig')
    L = ['# Per-source test summary (N=100, 4 DualFusion models, final 10-source setup)', '',
         f'Total {len(df)} battery-model samples. Battery selection = official test split per source, no extra selection.', '',
         agg.to_markdown() if hasattr(agg, 'to_markdown') else agg.to_string()]
    with open(os.path.join(OUT, 'per_source_report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print(agg.to_string())
    print(f'Total samples: {len(df)} (expected 436)', flush=True)


if __name__ == '__main__':
    main()

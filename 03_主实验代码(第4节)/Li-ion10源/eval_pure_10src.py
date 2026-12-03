# -*- coding: utf-8 -*-
"""
11.17 实验 T4 —— 纯基线侧逐源评估（10 源口径）
=====================================================================
与 11.12 eval_pure_noISU.py 逐行同口径，唯一改动：
  1) 补丁 → exclude_isuilcc_michexp
  2) 检查点根目录 → checkpoints_11_17_no2src
  3) 源列表 = 10 源
  4) 输出 → 本实验 数据记录/
"""
import sys, os, json, joblib
import numpy as np
import torch
from types import SimpleNamespace

BASE = 'd:/workspace/batterylife/总结/Li-ion各源的补充实验11.17'
sys.path.insert(0, os.path.join(BASE, '代码'))
import exclude_isuilcc_michexp  # 划分补丁

sys.path.insert(0, 'd:/workspace/baseline/BatteryLife')
os.chdir('d:/workspace/baseline/BatteryLife')
from data_provider.data_loader import Dataset_original, my_collate_fn_baseline
from data_provider import data_split_recorder as _sr
from torch.utils.data import DataLoader

DEVICE = torch.device('cuda')
ET = 100
CKPT = 'd:/workspace/batterylife/checkpoints_11_17_no2src'
OUT = os.path.join(BASE, '数据记录')

MODELS = ['CPMLP', 'CPGRU', 'CPLSTM', 'CPTransformer']
SRCS = ['XJTU', 'HUST', 'MATR', 'Stanford', 'RWTH', 'CALCE', 'HNEI', 'SNL',
        'MICH', 'Tongji', 'UL_PUR']


def find_ckpt(mname):
    d = os.path.join(CKPT, f'{mname}_et100_s42')
    assert os.path.exists(os.path.join(d, 'pytorch_model.bin')), d
    return d


def load_pure(mname):
    import importlib
    ckpt = find_ckpt(mname)
    d = json.load(open(os.path.join(ckpt, 'args.json')))
    args = SimpleNamespace(**d)
    args.num_workers = 0
    args.early_cycle_threshold = ET
    args.root_path = 'd:/workspace/baseline/dataset'
    model = importlib.import_module(f'models.{mname}').Model(args).float().to(DEVICE)
    sd = torch.load(os.path.join(ckpt, 'pytorch_model.bin'), map_location=DEVICE, weights_only=False)
    model.load_state_dict(sd['model_state_dict'], strict=False)
    model.eval()
    ls = joblib.load(os.path.join(ckpt, 'label_scaler'))
    return model, args, ls


def eval_one_battery(model, args, ls, file_name):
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
            out = model(x, mk).squeeze(-1).cpu().numpy()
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
        model, args, ls = load_pure(mname)
        print(f'== {mname}', flush=True)
        for src in SRCS:
            files = getattr(_sr.split_recorder, f'{src}_test_files')
            for f in files:
                out = eval_one_battery(model, args, ls, f)
                if out is None:
                    continue
                p, t = out
                rows.append(dict(model=mname, source=src, battery=f,
                                 pred=round(float(p), 1), true=round(float(t), 1),
                                 ape=round(abs(p - t) / t, 4)))
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, '逐电池_N100_纯基线.csv'), index=False, encoding='utf-8-sig')
    agg = df.groupby('source').agg(
        电池数=('battery', 'size'),
        平均APE=('ape', 'mean'),
        最好APE=('ape', 'min'),
        最差APE=('ape', 'max'),
        中位APE=('ape', 'median')).round(4)
    agg = agg.sort_values('平均APE', ascending=False)
    agg.to_csv(os.path.join(OUT, '各源汇总_N100_纯基线.csv'), encoding='utf-8-sig')
    L = ['# 各源测试汇总（N=100，纯模型基线 4 模型，10 源最终口径）', '',
         f'共 {len(df)} 个电池-模型样本。电池选择 = 各源官方测试划分，无额外挑选。', '',
         agg.to_markdown() if hasattr(agg, 'to_markdown') else agg.to_string()]
    with open(os.path.join(OUT, '各源测试报告_纯基线.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print(agg.to_string())
    print(f'样本总数: {len(df)} (预期 436)', flush=True)


if __name__ == '__main__':
    main()

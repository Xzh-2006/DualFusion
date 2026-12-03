"""
Per-cycle evaluation (N=1..ET) of physics-fused models trained with
work-log final params (checkpoints_phys_final). Averages per-cycle
metrics across seeds, compares N=ET MAPE with the paper baseline.

Outputs per-cycle CSVs + summary table to d:/workspace/our model/8.17/phys_final/
"""
import sys, os, json, csv, joblib, glob
import numpy as np
import torch
from types import SimpleNamespace

sys.path.insert(0, 'd:/workspace/baseline/BatteryLife')
os.chdir('d:/workspace/baseline/BatteryLife')

from data_provider.data_loader import Dataset_original, my_collate_fn_baseline
from torch.utils.data import DataLoader

CKPT_ROOT = 'd:/workspace/batterylife/checkpoints_phys_final_abcv2'
OUT_DIR = 'd:/workspace/our model/10.15/feature_fix_experiments/eval_csv_abcv2'
device = torch.device('cuda')

# Paper baseline MAPE at N=ET (BatteryLife KDD 2025)
PAPER = {
    ('MIX_large', 'CPMLP'): 0.179, ('MIX_large', 'CPGRU'): 0.189, ('MIX_large', 'CPLSTM'): 0.196,
    ('CALB', 'CPMLP'): 0.140, ('CALB', 'CPGRU'): 0.141, ('CALB', 'CPLSTM'): 0.156,
    ('NAion', 'CPMLP'): 0.274, ('NAion', 'CPGRU'): 0.298, ('NAion', 'CPLSTM'): 0.272,
    ('ZN-coin', 'CPMLP'): 0.558, ('ZN-coin', 'CPGRU'): 0.616, ('ZN-coin', 'CPLSTM'): 0.932,
    ('MIX_large', 'CPTransformer'): 0.184, ('ZN-coin', 'CPTransformer'): 0.515,
    ('NAion', 'CPTransformer'): 0.255, ('CALB', 'CPTransformer'): 0.149,
}
DS_ET = {'MIX_large': 100, 'CALB': 100, 'NAion': 100, 'ZN-coin': 100}
SEEDS = [42, 2021, 2024]


def evaluate_seed(ckpt_dir, et):
    with open(os.path.join(ckpt_dir, 'args.json')) as f:
        d = json.load(f)
    d['is_training'] = 0
    d['num_workers'] = 0
    d['early_cycle_threshold'] = et
    d['root_path'] = 'd:/workspace/baseline/dataset'
    args = SimpleNamespace(**d)

    base = args.model.replace('_Phys', '').replace('_Dual', '')
    if base == 'CPMLP':
        if '_Dual' in args.model:
            from models.CPMLP_Dual import Model
        else:
            from models.CPMLP_Phys import Model
    elif base == 'CPGRU':
        if '_Dual' in args.model:
            from models.CPGRU_Dual import Model
        else:
            from models.CPGRU_Phys import Model
    elif base == 'CPTransformer':
        if '_Dual' in args.model:
            from models.CPTransformer_Dual import Model
        else:
            from models.CPTransformer import Model
    else:
        if '_Dual' in args.model:
            from models.CPLSTM_Dual import Model
        else:
            from models.CPLSTM_Phys import Model
    model = Model(args).float().to(device)
    sd = torch.load(os.path.join(ckpt_dir, 'pytorch_model.bin'), map_location=device, weights_only=False)
    model.load_state_dict(sd['model_state_dict'], strict=False)
    model.eval()

    ls = joblib.load(os.path.join(ckpt_dir, 'label_scaler'))
    # Phys feature standardization stats (if model trained with --phys_norm)
    pstats = None
    sp = os.path.join(ckpt_dir, 'phys_stats.npz')
    if os.path.exists(sp):
        z = np.load(sp)
        pstats = (torch.from_numpy(z['mean']).float().to(device),
                  torch.from_numpy(z['std']).float().to(device))
    test_ds = Dataset_original(args, 'test', label_scaler=ls, eval_cycle_min=1, eval_cycle_max=et)
    test_dl = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0,
                         collate_fn=my_collate_fn_baseline)

    cp, ct = {n: [] for n in range(1, et + 1)}, {n: [] for n in range(1, et + 1)}
    with torch.no_grad():
        for batch in test_dl:
            bd = list(batch)
            x = bd[0].float().to(device)
            mk = bd[1].float().to(device)
            phys = bd[7].float().to(device) if len(bd) > 7 and bd[7] is not None else None
            if phys is not None and pstats is not None:
                phys = (phys - pstats[0]) / pstats[1]
            preds = model(x, mk, phys_features=phys).squeeze(-1).cpu().numpy()
            cc = mk.sum(dim=1).cpu().numpy().astype(int)
            for i in range(len(preds)):
                n = int(cc[i])
                if 1 <= n <= et:
                    cp[n].append(preds[i].item())
                    ct[n].append(bd[2].numpy()[i].item())

    mape_c, rmse_c, mae_c = [], [], []
    for n in range(1, et + 1):
        p = np.array(cp[n]).reshape(-1, 1)
        t = np.array(ct[n]).reshape(-1, 1)
        p = ls.inverse_transform(p).flatten()
        t = ls.inverse_transform(t).flatten()
        if len(p) > 0 and (t > 0).all():
            mape_c.append(float(np.mean(np.abs(p - t) / t)))
            rmse_c.append(float(np.sqrt(np.mean((p - t) ** 2))))
            mae_c.append(float(np.mean(np.abs(p - t))))
        else:
            mape_c.append(float('nan'))
            rmse_c.append(float('nan'))
            mae_c.append(float('nan'))
    return mape_c, rmse_c, mae_c


def mean_curves(curves):
    """Elementwise mean over seeds, skipping NaN."""
    out = []
    for n in range(len(curves[0])):
        vals = [c[n] for c in curves if not np.isnan(c[n])]
        out.append(float(np.mean(vals)) if vals else float('nan'))
    return out


def find_ckpts(ds, base, feat, seed, select='mape', phys_norm=False, warmup=0, family='new', fusion='phys', phys_hidden=16, tag=''):
    suffix = 'Final' if select == 'mape' else 'Final_MAEsel'
    if family == 'old':
        suffix += '_OLD'
    if family == 'li2':
        suffix += '_LI2'
    if family == 'cpt2':
        suffix += '_CPT2'
    pn = '_PN' if phys_norm else ''
    w = f'_W{warmup}' if warmup else ''
    ph = f'_PH{phys_hidden}' if phys_hidden != 16 else ''
    tg = f'_T{tag}' if tag else ''
    mname = f'{base}_Dual' if fusion == 'dual' else f'{base}_Phys'
    pat = f'{mname}+{feat}_sl1_*_dataset{ds}_lossMSE_wd*_wlFalse_bs*_s{seed}-{mname}_{suffix}{pn}{w}{ph}{tg}'
    hits = glob.glob(os.path.join(CKPT_ROOT, pat))
    hits = [h for h in hits if os.path.exists(os.path.join(h, 'pytorch_model.bin'))]
    return hits


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--select', choices=['mape', 'mae'], default='mape')
    ap.add_argument('--datasets', nargs='*', default=['CALB', 'NAion', 'MIX_large'])
    ap.add_argument('--phys_norm', action='store_true')
    ap.add_argument('--warmup', type=int, default=0)
    ap.add_argument('--family', choices=['new', 'old', 'li2', 'cpt2'], default='new')
    ap.add_argument('--fusion', choices=['phys', 'dual'], default='phys')
    ap.add_argument('--phys_hidden', type=int, default=16)
    ap.add_argument('--tag', default='')
    ap.add_argument('--seeds', type=int, nargs='*', default=SEEDS)
    args_ap = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    summary_rows = []

    for ds in args_ap.datasets:
        et = DS_ET[ds]
        for base in ['CPMLP', 'CPGRU', 'CPLSTM', 'CPTransformer']:
            for feat in ['A', 'B', 'C', 'ABC', 'AB', 'AC', 'BC']:
                seed_curves = []
                seeds_used = []
                for seed in args_ap.seeds:
                    ckpts = find_ckpts(ds, base, feat, seed, select=args_ap.select,
                                       phys_norm=args_ap.phys_norm, warmup=args_ap.warmup,
                                       family=args_ap.family, fusion=args_ap.fusion,
                                       phys_hidden=args_ap.phys_hidden, tag=args_ap.tag)
                    if not ckpts:
                        print(f'  MISSING: {base}+{feat}@{ds} s{seed}', flush=True)
                        continue
                    mape_c, rmse_c, mae_c = evaluate_seed(ckpts[0], et)
                    seed_curves.append((mape_c, rmse_c, mae_c))
                    seeds_used.append(seed)
                    print(f'  {base}+{feat}@{ds} s{seed}: N={et} MAPE={mape_c[-1]:.4f}', flush=True)

                if not seed_curves:
                    continue

                mean_mape = mean_curves([c[0] for c in seed_curves])
                mean_rmse = mean_curves([c[1] for c in seed_curves])
                mean_mae = mean_curves([c[2] for c in seed_curves])

                # CSV
                mname = f'{base}_Dual' if args_ap.fusion == 'dual' else f'{base}_Phys'
                csv_path = os.path.join(OUT_DIR, f'{ds}_{mname}+{feat}_per_cycle_{args_ap.select}{"_PN" if args_ap.phys_norm else ""}{"_W"+str(args_ap.warmup) if args_ap.warmup else ""}{"_OLD" if args_ap.family=="old" else ""}{"_T"+args_ap.tag if args_ap.tag else ""}.csv')
                with open(csv_path, 'w', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['cycle', 'mape', 'rmse', 'mae', 'n_seeds'])
                    for n in range(1, et + 1):
                        w.writerow([n, f'{mean_mape[n-1]:.4f}', f'{mean_rmse[n-1]:.2f}',
                                    f'{mean_mae[n-1]:.2f}', len(seeds_used)])

                mape_final = mean_mape[-1]
                paper = PAPER[(ds, base)]
                rel = (mape_final - paper) / paper * 100
                summary_rows.append({
                    'dataset': ds, 'model': base, 'feat': feat,
                    'mape': mape_final, 'paper': paper, 'rel': rel,
                    'beat': mape_final < paper, 'n_seeds': len(seeds_used),
                })

    # Summary
    print('\n' + '=' * 90)
    print(f'{"Dataset":<10} {"Model":<8} {"Feat":<5} {"MAPE(N=ET)":>12} {"Paper":>8} {"Rel%":>8}  Verdict')
    print('=' * 90)
    n_beat = 0
    n_total = 0
    for r in sorted(summary_rows, key=lambda r: (r['dataset'], r['model'], r['feat'])):
        n_total += 1
        n_beat += int(r['beat'])
        print(f'{r["dataset"]:<10} {r["model"]:<8} +{r["feat"]:<4} {r["mape"]:>12.4f} '
              f'{r["paper"]:>8.3f} {r["rel"]:>+8.1f}  {"beat" if r["beat"] else "miss"}')
    print('=' * 90)
    print(f'TOTAL: {n_beat}/{n_total} ({n_beat/n_total*100:.0f}%) beat the paper baseline')

    sum_name = f'summary_vs_paper_{args_ap.select}{"_PN" if args_ap.phys_norm else ""}{"_W"+str(args_ap.warmup) if args_ap.warmup else ""}{"_OLD" if args_ap.family=="old" else ""}{"_Dual" if args_ap.fusion=="dual" else ""}{"_T"+args_ap.tag if args_ap.tag else ""}.csv'
    with open(os.path.join(OUT_DIR, sum_name), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'model', 'feat', 'mape', 'paper', 'rel_pct', 'beat', 'n_seeds'])
        for r in sorted(summary_rows, key=lambda r: (r['dataset'], r['model'], r['feat'])):
            w.writerow([r['dataset'], r['model'], r['feat'], f'{r["mape"]:.4f}',
                        r['paper'], f'{r["rel"]:.1f}', int(r['beat']), r['n_seeds']])
    print(f'Saved: {os.path.join(OUT_DIR, f"summary_vs_paper_{args_ap.select}.csv")}')


if __name__ == '__main__':
    main()

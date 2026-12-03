"""
Train physics-fused models (CPMLP_Phys/CPGRU_Phys/CPLSTM_Phys) with the
FINAL work-log hyperparameters (the baseline work log, Section 4), using the
paper's training protocol: val MAPE (original units) early stopping,
least_epochs/patience, Adam + MSE, up to 100 epochs, 3 seeds.

Datasets: CALB / NAion (et=100), MIX_large (et=100 if RAM allows).
Features: A=[0,1,2] dV/dt, B=[3] ICA, C=[4] R, ABC=all 5 dims.

Output: d:/workspace/batterylife/checkpoints_phys_final/<name>/
        args.json + pytorch_model.bin + label_scaler + history.json
"""
import sys, os, json, joblib, time, random, argparse
import numpy as np
import torch
import torch.nn as nn
from types import SimpleNamespace

sys.path.insert(0, 'd:/workspace/baseline/BatteryLife')
os.chdir('d:/workspace/baseline/BatteryLife')

from data_provider.data_loader import Dataset_original, my_collate_fn_baseline
from torch.utils.data import DataLoader

DEVICE = torch.device('cuda')
EPOCHS = 100
CKPT_ROOT = 'd:/workspace/batterylife/checkpoints_phys_final_abcv2'
TEMPLATE = 'd:/workspace/batterylife/checkpoints/CPMLP_sl1_lr5e-05_dm32_nh4_el12_dl7_df256_lradjconstant_datasetMIX_large_lossMSE_wd0.0_wlFalse_bs8_s42-CPMLP/args.json'

# ============================================================
# Work-log FINAL hyperparameters (verified against checkpoints_opt args.json)
# CPMLP CALB is per-seed; everything else is uniform across seeds.
# ============================================================
CALB_CPMLP_SEEDS = {
    42:   dict(d_model=64,  d_ff=128, e_layers=12, d_layers=6, lstm_layers=1, dropout=0.1,  lr=5e-5, batch=8, lradj='constant', wd=0.0),
    2021: dict(d_model=32,  d_ff=64,  e_layers=12, d_layers=6, lstm_layers=1, dropout=0.2,  lr=5e-5, batch=8, lradj='constant', wd=0.0),
    2024: dict(d_model=256, d_ff=128, e_layers=12, d_layers=6, lstm_layers=1, dropout=0.05, lr=5e-5, batch=8, lradj='constant', wd=0.0),
}

HP = {
    ('CALB', 'CPMLP'):  None,  # per-seed above
    ('CALB', 'CPGRU'):  dict(d_model=32,  d_ff=128, e_layers=4,  d_layers=1, lstm_layers=2, dropout=0.1,  lr=5e-5, batch=8,  lradj='constant', wd=0.0),
    ('CALB', 'CPLSTM'): dict(d_model=128, d_ff=128, e_layers=6,  d_layers=1, lstm_layers=2, dropout=0.1,  lr=5e-5, batch=4,  lradj='constant', wd=0.0),
    ('NAion', 'CPMLP'): dict(d_model=128, d_ff=256, e_layers=4,  d_layers=7, lstm_layers=1, dropout=0.05, lr=5e-5, batch=8,  lradj='constant', wd=1e-4),
    ('NAion', 'CPGRU'): dict(d_model=64,  d_ff=128, e_layers=4,  d_layers=1, lstm_layers=3, dropout=0.05, lr=1e-4, batch=16, lradj='constant', wd=0.0),
    ('NAion', 'CPLSTM'):dict(d_model=128, d_ff=256, e_layers=2,  d_layers=1, lstm_layers=1, dropout=0.1,  lr=5e-5, batch=64, lradj='COS',     wd=0.0),
    # Li-ion (MIX_large): paper Selected_hyperparameters, et=100 if memory allows
    ('MIX_large', 'CPMLP'):  dict(d_model=32,  d_ff=256, e_layers=12, d_layers=7, lstm_layers=1, dropout=0.0,  lr=5e-5, batch=8,  lradj='constant', wd=0.0),
    ('MIX_large', 'CPGRU'):  dict(d_model=32,  d_ff=32,  e_layers=9,  d_layers=1, lstm_layers=2, dropout=0.05, lr=5e-4, batch=4,  lradj='constant', wd=0.0),
    ('MIX_large', 'CPLSTM'): dict(d_model=128, d_ff=256, e_layers=10, d_layers=1, lstm_layers=2, dropout=0.05, lr=5e-5, batch=8,  lradj='constant', wd=0.0),
    # Zn-ion: work-log final params
    ('ZN-coin', 'CPMLP'):  dict(d_model=64,  d_ff=64,  e_layers=5, d_layers=9, lstm_layers=1, dropout=0.1,  lr=5e-4, batch=16, lradj='constant', wd=0.0),
    ('ZN-coin', 'CPGRU'):  dict(d_model=256, d_ff=256, e_layers=8, d_layers=1, lstm_layers=2, dropout=0.05, lr=5e-4, batch=16, lradj='constant', wd=0.0),
    ('ZN-coin', 'CPLSTM'): dict(d_model=128, d_ff=256, e_layers=4, d_layers=1, lstm_layers=2, dropout=0.05, lr=5e-4, batch=16, lradj='constant', wd=0.0),
}

# least_epochs / patience per dataset (work log section 4)
EARLY_STOP = {
    'CALB':     (15, 12),
    'NAion':    (15, 12),
    'MIX_large': (10, 10),
    'ZN-coin':  (10, 8),
}
ET = {'CALB': 100, 'NAion': 100, 'MIX_large': 100, 'ZN-coin': 100}

FEATS = {'A': [0, 1, 2], 'B': [3], 'C': [4], 'ABC': [0, 1, 2, 3, 4],
         'AB': [0, 1, 2, 3], 'AC': [0, 1, 2, 4], 'BC': [3, 4]}

# Old config family (checkpoints_paper params, 8.13 phys archive) — for comparison
HP_OLD = {
    ('CALB', 'CPMLP'):  dict(d_model=128, d_ff=128, e_layers=7,  d_layers=7, lstm_layers=1, dropout=0.1,  lr=5e-5, batch=4,  lradj='COS',     wd=1e-4),
    ('CALB', 'CPGRU'):  dict(d_model=32,  d_ff=256, e_layers=2,  d_layers=1, lstm_layers=2, dropout=0.05, lr=5e-5, batch=4,  lradj='constant', wd=0.0),
    ('CALB', 'CPLSTM'): dict(d_model=128, d_ff=128, e_layers=6,  d_layers=1, lstm_layers=2, dropout=0.1,  lr=5e-5, batch=4,  lradj='constant', wd=0.0),
    ('NAion', 'CPMLP'): dict(d_model=128, d_ff=128, e_layers=4,  d_layers=7, lstm_layers=1, dropout=0.05, lr=5e-5, batch=8,  lradj='constant', wd=0.0),
    ('NAion', 'CPGRU'): dict(d_model=64,  d_ff=128, e_layers=4,  d_layers=1, lstm_layers=2, dropout=0.05, lr=5e-5, batch=16, lradj='constant', wd=0.0),
    ('NAion', 'CPLSTM'):dict(d_model=128, d_ff=256, e_layers=2,  d_layers=1, lstm_layers=2, dropout=0.1,  lr=5e-5, batch=64, lradj='COS',     wd=0.0),
}


# CPTransformer final config (OPT 3 seeds / paper config)
CALB_CPT_SEEDS = {
    42:   dict(d_model=256, d_ff=256, e_layers=6, d_layers=7, lstm_layers=1, dropout=0.05, lr=5e-5, batch=64, lradj='COS',     wd=0.0, n_heads=8),
    2021: dict(d_model=64,  d_ff=256, e_layers=9, d_layers=9, lstm_layers=1, dropout=0.2,  lr=5e-5, batch=8,  lradj='constant', wd=0.0, n_heads=8),
    2024: dict(d_model=128, d_ff=256, e_layers=7, d_layers=6, lstm_layers=1, dropout=0.1,  lr=5e-5, batch=4,  lradj='constant', wd=0.0, n_heads=8),
}
HP_CPT = {
    ('NAion', 'CPTransformer'):     dict(d_model=128, d_ff=128, e_layers=4, d_layers=9,  lstm_layers=1, dropout=0.1, lr=5e-5,  batch=16, lradj='constant', wd=0.0, n_heads=8),
    ('MIX_large', 'CPTransformer'): dict(d_model=256, d_ff=64,  e_layers=1, d_layers=12, lstm_layers=1, dropout=0.0, lr=5e-5,  batch=8,  lradj='constant', wd=0.0, n_heads=8),
    ('ZN-coin', 'CPTransformer'):   dict(d_model=64,  d_ff=128, e_layers=1, d_layers=11, lstm_layers=1, dropout=0.0, lr=0.001, batch=16, lradj='constant', wd=0.0, n_heads=8),
}

# CALB CPTransformer uniform config (best s2021 config applied to all seeds)
HP_CPT2 = {
    ('CALB', 'CPTransformer'): dict(d_model=64, d_ff=256, e_layers=9, d_layers=9, lstm_layers=1, dropout=0.2, lr=5e-5, batch=8, lradj='constant', wd=0.0, n_heads=8),
}

# Li-ion alternate config (Dual-specific, wider + dropout regularization)
HP_LI2 = {
    ('MIX_large', 'CPMLP'): dict(d_model=64,  d_ff=256, e_layers=12, d_layers=7, lstm_layers=1, dropout=0.1,  lr=5e-5, batch=8,  lradj='constant', wd=0.0),
    ('MIX_large', 'CPGRU'): dict(d_model=64,  d_ff=64,  e_layers=9,  d_layers=1, lstm_layers=2, dropout=0.05, lr=5e-4, batch=4,  lradj='constant', wd=0.0),
    ('MIX_large', 'CPTransformer'): dict(d_model=256, d_ff=64, e_layers=1, d_layers=12, lstm_layers=1, dropout=0.0, lr=5e-5, batch=16, lradj='constant', wd=0.0, n_heads=8),
}

def get_hp(ds, base, seed, family='new'):
    if family == 'old':
        return HP_OLD[(ds, base)]
    if family == 'li2':
        return HP_LI2[(ds, base)]
    if family == 'cpt2':
        return HP_CPT2[(ds, base)]
    if base == 'CPTransformer':
        if (ds, base) == ('CALB', 'CPTransformer'):
            return CALB_CPT_SEEDS.get(seed, CALB_CPT_SEEDS[42])
        return HP_CPT[(ds, base)]
    if (ds, base) == ('CALB', 'CPMLP'):
        return CALB_CPMLP_SEEDS.get(seed, CALB_CPMLP_SEEDS[42])  # extra seeds reuse s42 config
    return HP[(ds, base)]


def build_args(ds, base, feat_key, seed, family='new', fusion='phys', phys_hidden=16, fusion_path='both'):
    with open(TEMPLATE) as f:
        d = json.load(f)
    hp = get_hp(ds, base, seed, family)
    pi = FEATS[feat_key]
    model_name = f'{base}_Dual' if fusion == 'dual' else f'{base}_Phys'
    if 'n_heads' in hp:
        d['n_heads'] = hp['n_heads']
    d.update({
        'model': model_name, 'dataset': ds, 'seed': seed,
        'batch_size': hp['batch'], 'learning_rate': hp['lr'],
        'd_model': hp['d_model'], 'd_ff': hp['d_ff'],
        'e_layers': hp['e_layers'], 'd_layers': hp['d_layers'],
        'lstm_layers': hp['lstm_layers'], 'dropout': hp['dropout'],
        'lradj': hp['lradj'], 'wd': hp['wd'],
        'early_cycle_threshold': ET[ds], 'is_training': 1,
        'num_workers': 0, 'root_path': 'd:/workspace/baseline/dataset',
        'checkpoints': CKPT_ROOT,
        'phys_indices': pi, 'phys_dim': len(pi), 'phys_hidden': phys_hidden,
        'fusion_path': fusion_path,
    })
    return SimpleNamespace(**d)


def get_ckpt_dir(args, ds, base, feat_key, seed, select='mape', family='new'):
    hp = get_hp(ds, base, seed, family)
    suffix = 'Final' if select == 'mape' else 'Final_MAEsel'
    if family == 'old':
        suffix += '_OLD'
    if family == 'li2':
        suffix += '_LI2'
    if family == 'cpt2':
        suffix += '_CPT2'
    name = (f'{args.model}+{feat_key}_sl1_lr{hp["lr"]}_dm{hp["d_model"]}_nh{hp["lstm_layers"]}'
            f'_el{hp["e_layers"]}_dl{hp["d_layers"]}_df{hp["d_ff"]}_lradj{hp["lradj"]}'
            f'_dataset{ds}_lossMSE_wd{hp["wd"]}_wlFalse_bs{hp["batch"]}_s{seed}-{args.model}_{suffix}')
    return os.path.join(args.checkpoints, name)


def load_model(args):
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
    return Model(args).float().to(DEVICE)


def mape_orig(preds_scaled, labels_scaled, scaler):
    """MAPE in original units via label scaler inverse transform."""
    p = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    t = scaler.inverse_transform(labels_scaled.reshape(-1, 1)).flatten()
    ok = t > 0
    return float(np.mean(np.abs(p[ok] - t[ok]) / t[ok])) if ok.sum() else float('inf')


def evaluate(model, dl, scaler, metric='mape', phys_stats=None):
    """metric='mape': MAPE in original units; metric='mae': MAE in scaled space."""
    model.eval()
    vp_list, vt_list = [], []
    with torch.no_grad():
        for batch in dl:
            bd = list(batch)
            x = bd[0].float().to(DEVICE)
            mk = bd[1].float().to(DEVICE)
            y = bd[2].float().to(DEVICE).squeeze(-1)
            phys = bd[7].float().to(DEVICE) if len(bd) > 7 and bd[7] is not None else None
            if phys is not None and phys_stats is not None:
                phys = (phys - phys_stats[0]) / phys_stats[1]
            out = model(x, mk, phys_features=phys).squeeze(-1)
            vp_list.append(out.cpu())
            vt_list.append(y.cpu())
    vp = torch.cat(vp_list).numpy()
    vt = torch.cat(vt_list).numpy()
    ok = np.isfinite(vp) & np.isfinite(vt)
    if metric == 'mape':
        return mape_orig(vp[ok], vt[ok], scaler)
    else:
        return float(np.mean(np.abs(vp[ok] - vt[ok]))) if ok.sum() else float('inf')


def train_one(ds, base, feat_key, seed, epochs=EPOCHS, select='mape', phys_norm=False, warmup=0, family='new', fusion='phys', phys_hidden=16, tag='', dropout_ov=None, fusion_path='both'):
    args = build_args(ds, base, feat_key, seed, family, fusion, phys_hidden, fusion_path)
    if dropout_ov is not None:
        args.dropout = dropout_ov
    ckpt_dir = get_ckpt_dir(args, ds, base, feat_key, seed, select, family)
    if phys_norm:
        ckpt_dir += '_PN'
    if warmup:
        ckpt_dir += f'_W{warmup}'
    if phys_hidden != 16:
        ckpt_dir += f'_PH{phys_hidden}'
    if tag:
        ckpt_dir += f'_T{tag}'
    label = f'{base}_Phys+{feat_key}@{ds}_s{seed}[{select}{",pn" if phys_norm else ""}{f",w{warmup}" if warmup else ""}]'

    if os.path.exists(os.path.join(ckpt_dir, 'pytorch_model.bin')):
        print(f'  SKIP (exists): {label}', flush=True)
        return

    os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(ckpt_dir, 'args.json'), 'w') as f:
        json.dump({k: (v if not isinstance(v, list) else v) for k, v in vars(args).items()}, f, indent=2)

    hp = get_hp(ds, base, seed, family)
    least_epochs, patience = EARLY_STOP[ds]
    print(f'\n{"="*62}\nTraining: {label}\n{"="*62}', flush=True)
    print(f'  dm={hp["d_model"]} df={hp["d_ff"]} el={hp["e_layers"]} dl={hp["d_layers"]} '
          f'lstm={hp["lstm_layers"]} dr={hp["dropout"]} lr={hp["lr"]} bs={hp["batch"]} '
          f'lradj={hp["lradj"]} wd={hp["wd"]} et={ET[ds]} phys_dim={args.phys_dim} '
          f'least={least_epochs} pat={patience}', flush=True)

    # Deterministic seeding
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Data
    print('  Loading data...', end=' ', flush=True)
    t0 = time.time()
    train_ds = Dataset_original(args, 'train')
    scaler = train_ds.return_label_scaler()
    val_ds = Dataset_original(args, 'val', label_scaler=scaler)
    print(f'{len(train_ds)} train, {len(val_ds)} val ({time.time()-t0:.0f}s)', flush=True)

    train_dl = DataLoader(train_ds, batch_size=hp['batch'], shuffle=True, num_workers=0,
                          collate_fn=my_collate_fn_baseline, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=hp['batch'], shuffle=False, num_workers=0,
                        collate_fn=my_collate_fn_baseline)
    joblib.dump(scaler, os.path.join(ckpt_dir, 'label_scaler'))

    # Optional: per-dimension standardization of phys features (fit on train set)
    phys_mean = phys_std = None
    if phys_norm:
        allp = []
        for batch in train_dl:
            bd = list(batch)
            if len(bd) > 7 and bd[7] is not None:
                allp.append(bd[7].numpy())
        P = np.concatenate(allp, axis=0)  # [N, L, phys_dim]
        P = P.reshape(-1, P.shape[-1])
        phys_mean = P.mean(axis=0, keepdims=True)
        phys_std = P.std(axis=0, keepdims=True) + 1e-8
        np.savez(os.path.join(ckpt_dir, 'phys_stats.npz'), mean=phys_mean, std=phys_std)
        print(f'  Phys stats: mean={phys_mean.flatten()} std={phys_std.flatten()}', flush=True)

    model = load_model(args)
    print(f'  Params: {sum(p.numel() for p in model.parameters()):,}', flush=True)

    # Phys stats as torch tensors for normalization
    if phys_norm:
        pmean_t = torch.from_numpy(phys_mean).float().to(DEVICE)
        pstd_t = torch.from_numpy(phys_std).float().to(DEVICE)
        phys_stats_t = (pmean_t, pstd_t)
    else:
        phys_stats_t = None

    opt = torch.optim.Adam(model.parameters(), lr=hp['lr'], weight_decay=hp['wd'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if hp['lradj'] == 'COS' else None
    criterion = nn.MSELoss()

    best_val_metric = float('inf')
    best_state = None
    best_epoch = -1
    bad_epochs = 0
    history = []

    for epoch in range(epochs):
        model.train()
        tl, nb = 0.0, 0
        for batch in train_dl:
            bd = list(batch)
            x = bd[0].float().to(DEVICE)
            mk = bd[1].float().to(DEVICE)
            y = bd[2].float().to(DEVICE).squeeze(-1)
            phys = bd[7].float().to(DEVICE) if len(bd) > 7 and bd[7] is not None else None
            if phys is not None and phys_stats_t is not None:
                phys = (phys - phys_stats_t[0]) / phys_stats_t[1]
            opt.zero_grad()
            out = model(x, mk, phys_features=phys).squeeze(-1)
            loss = criterion(out, y)
            if torch.isnan(loss):
                print(f'  NaN at epoch {epoch}! abort', flush=True)
                return
            loss.backward()
            opt.step()
            tl += loss.item()
            nb += 1

        if sched:
            sched.step()

        val_metric = evaluate(model, val_dl, scaler, metric=select, phys_stats=phys_stats_t)
        # Warm-up: do not let (nearly-)untrained epochs win best-model tracking.
        # Still val-MAP(E)-based selection; fixes the mean-predictor trap on tiny val sets.
        improved = epoch >= warmup and val_metric < best_val_metric
        if improved:
            best_val_metric = val_metric
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            bad_epochs = 0
        elif epoch >= warmup:
            bad_epochs += 1

        history.append({'epoch': epoch, 'train_loss': tl / nb if nb else float('nan'),
                        f'val_{select}': val_metric})
        if epoch == 0 or (epoch + 1) % 10 == 0 or improved:
            print(f'  Ep {epoch+1:3d}: loss={tl/nb if nb else 0:.4f} val_{select}={val_metric:.4f} '
                  f'best={best_val_metric:.4f}@{best_epoch+1}', flush=True)

        if select == 'mape' and epoch + 1 >= least_epochs and bad_epochs >= patience:
            print(f'  Early stop at epoch {epoch+1} (patience {patience})', flush=True)
            break

    model.load_state_dict(best_state)
    torch.save({'model_state_dict': model.state_dict(), f'val_{select}': best_val_metric,
                'epoch': best_epoch}, os.path.join(ckpt_dir, 'pytorch_model.bin'))
    with open(os.path.join(ckpt_dir, 'history.json'), 'w') as f:
        json.dump(history, f)
    print(f'  Done: best_val_{select}={best_val_metric:.4f} @ epoch {best_epoch+1}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='*', default=['CALB', 'NAion'])
    ap.add_argument('--models', nargs='*', default=['CPMLP', 'CPGRU', 'CPLSTM'])
    ap.add_argument('--feats', nargs='*', default=['A', 'B', 'C', 'ABC'])
    ap.add_argument('--seeds', type=int, nargs='*', default=[42, 2021, 2024])
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--select', choices=['mape', 'mae'], default='mape',
                    help='mape: val MAPE (orig units) early stop (paper protocol); '
                         'mae: fixed epochs, best val MAE (scaled) — avoids mean-predictor trap on tiny val sets')
    ap.add_argument('--phys_norm', action='store_true',
                    help='Standardize phys features per-dimension (fit on train)')
    ap.add_argument('--warmup', type=int, default=0,
                    help='Only allow best-model selection from this epoch onward (val-MAPE still used)')
    ap.add_argument('--family', choices=['new', 'old', 'li2', 'cpt2'], default='new',
                    help='new: work-log final params; old: checkpoints_paper params; li2: Li-ion alternate; cpt2: CALB CPT uniform')
    ap.add_argument('--fusion', choices=['phys', 'dual'], default='phys',
                    help='phys: original fusion; dual: unified DualFusion (EmbedAdd+LateFusion)')
    ap.add_argument('--fusion_path', choices=['both', 'embed', 'late', 'concat'], default='both',
                    help='Ablation switch: both=dual path (default) / embed=EmbedAdd only / late=LateFusion only / concat=original head concatenation')
    ap.add_argument('--phys_hidden', type=int, default=16)
    ap.add_argument('--tag', default='')
    ap.add_argument('--dropout', type=float, default=None, help='override dropout rate')
    args_ap = ap.parse_args()

    total = len(args_ap.datasets) * len(args_ap.models) * len(args_ap.feats) * len(args_ap.seeds)
    print(f'Phys-fusion training (work-log final params, val-MAPE early stop): '
          f'{total} runs → {CKPT_ROOT}', flush=True)

    for ds in args_ap.datasets:
        for base in args_ap.models:
            for feat in args_ap.feats:
                for seed in args_ap.seeds:
                    t0 = time.time()
                    try:
                        train_one(ds, base, feat, seed, epochs=args_ap.epochs,
                                  select=args_ap.select, phys_norm=args_ap.phys_norm,
                                  warmup=args_ap.warmup, family=args_ap.family,
                                  fusion=args_ap.fusion, phys_hidden=args_ap.phys_hidden,
                                  tag=args_ap.tag, dropout_ov=args_ap.dropout,
                                  fusion_path=args_ap.fusion_path)
                        print(f'  [{ds} {base}+{feat} s{seed}] {(time.time()-t0)/60:.1f} min', flush=True)
                    except Exception as e:
                        print(f'  ERROR [{ds} {base}+{feat} s{seed}]: {e}', flush=True)
    print('\nAll requested runs finished.', flush=True)

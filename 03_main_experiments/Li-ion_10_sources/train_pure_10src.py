# -*- coding: utf-8 -*-
"""
11.17 Experiment T3 -- retraining the 4 pure-baseline models (10-source setup: excluding ISU_ILCC + MICH_EXP)
=====================================================================
Character-for-character identical to 11.12 train_pure_noISU.py (protocol,
hyperparameters, seeds), with the only changes:
  1) load exclude_isuilcc_michexp (drop two sources from the split)
  2) output directory -> checkpoints_11_17_no2src/<M>_et100_s42
"""
import sys, os, json, joblib, time, random
import numpy as np
import torch
import torch.nn as nn
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exclude_isuilcc_michexp  # data-split patch

sys.path.insert(0, 'd:/workspace/baseline/BatteryLife')
os.chdir('d:/workspace/baseline/BatteryLife')
from data_provider.data_loader import Dataset_original, my_collate_fn_baseline
from torch.utils.data import DataLoader

DEVICE = torch.device('cuda')
EPOCHS = 100
CKPT_ROOT = 'd:/workspace/batterylife/checkpoints_11_17_no2src'

ARGS_BASE = {
    'CPMLP':         dict(d_model=32,  n_heads=8, lstm_layers=7,  e_layers=12, d_layers=7,  d_ff=256, dropout=0.0,  learning_rate=5e-5, batch_size=8),
    'CPGRU':         dict(d_model=32,  n_heads=8, lstm_layers=2,  e_layers=9,  d_layers=2,  d_ff=32,  dropout=0.05, learning_rate=5e-4, batch_size=4),
    'CPLSTM':        dict(d_model=128, n_heads=8, lstm_layers=2,  e_layers=10, d_layers=2,  d_ff=256, dropout=0.05, learning_rate=5e-5, batch_size=8),
    'CPTransformer': dict(d_model=256, n_heads=8, lstm_layers=12, e_layers=1,  d_layers=12, d_ff=64,  dropout=0.0,  learning_rate=5e-5, batch_size=8),
}


def build_args(mname):
    tpl = {
        'task_name': 'classification', 'is_training': 1,
        'model_id': f'{mname}_MIX_large_s42_et100_no2src', 'model_comment': mname,
        'model': mname, 'seed': 42, 'charge_discharge_length': 300,
        'dataset': 'MIX_large', 'data': 'Dataset_original',
        'root_path': 'd:/workspace/baseline/dataset', 'data_path': 'ETTh1.csv',
        'features': 'MS', 'target': 'OT', 'loader': 'modal', 'freq': 'h',
        'checkpoints': CKPT_ROOT, 'early_cycle_threshold': 100, 'seq_len': 1,
        'pred_len': 5, 'label_len': 50, 'seasonal_patterns': 'Monthly',
        'enc_in': 3, 'dec_in': 1, 'c_out': 1, 'moving_avg': 25, 'factor': 3,
        'embed': 'timeF', 'activation': 'relu', 'output_attention': False,
        'patch_len': 10, 'stride': 10, 'patch_len2': 10, 'stride2': 10,
        'prompt_domain': 0, 'output_num': 1, 'class_num': 8,
        'weighted_loss': False, 'weighted_sampling': False,
        'num_workers': 0, 'itr': 1, 'train_epochs': 100,
        'least_epochs': 10, 'patience': 10, 'wd': 0.0, 'des': 'Exp',
        'loss': 'MSE', 'lradj': 'constant', 'pct_start': 0.2,
        'use_amp': False, 'percent': 100, 'accumulation_steps': 1, 'mlp': 0,
        'alpha1': 0.15, 'alpha2': 0.1,
    }
    tpl.update(ARGS_BASE[mname])
    return SimpleNamespace(**tpl)


def load_model(args):
    if args.model == 'CPMLP':
        from models.CPMLP import Model
    elif args.model == 'CPGRU':
        from models.CPGRU import Model
    elif args.model == 'CPLSTM':
        from models.CPLSTM import Model
    else:
        from models.CPTransformer import Model
    return Model(args).float().to(DEVICE)


def evaluate(model, dl, scaler):
    model.eval()
    vp_list, vt_list = [], []
    with torch.no_grad():
        for batch in dl:
            bd = list(batch)
            x = bd[0].float().to(DEVICE)
            mk = bd[1].float().to(DEVICE)
            y = bd[2].float().to(DEVICE).squeeze(-1)
            out = model(x, mk).squeeze(-1)
            vp_list.append(out.cpu())
            vt_list.append(y.cpu())
    vp = torch.cat(vp_list).numpy()
    vt = torch.cat(vt_list).numpy()
    ok = np.isfinite(vp) & np.isfinite(vt)
    if not ok.sum():
        return float('inf')
    p = scaler.inverse_transform(vp[ok].reshape(-1, 1)).flatten()
    t = scaler.inverse_transform(vt[ok].reshape(-1, 1)).flatten()
    okk = t > 0
    return float(np.mean(np.abs(p[okk] - t[okk]) / t[okk])) if okk.sum() else float('inf')


def train_one(mname):
    args = build_args(mname)
    hp = ARGS_BASE[mname]
    ckpt_dir = os.path.join(CKPT_ROOT, f'{mname}_et100_s42')
    label = f'{mname}@MIX_large_no2src s42 et=100'

    if os.path.exists(os.path.join(ckpt_dir, 'pytorch_model.bin')):
        print(f'  SKIP (exists): {label}', flush=True)
        return

    os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(ckpt_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    print(f'\n{"="*64}\nTraining: {label}\n{"="*64}', flush=True)
    print(f'  dm={hp["d_model"]} df={hp["d_ff"]} el={hp["e_layers"]} dl={hp["d_layers"]} '
          f'lstm={hp["lstm_layers"]} dr={hp["dropout"]} lr={hp["learning_rate"]} '
          f'bs={hp["batch_size"]} et=100 least=10 pat=10', flush=True)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    print('  Loading data...', end=' ', flush=True)
    t0 = time.time()
    train_ds = Dataset_original(args, 'train')
    scaler = train_ds.return_label_scaler()
    val_ds = Dataset_original(args, 'val', label_scaler=scaler)
    print(f'{len(train_ds)} train, {len(val_ds)} val ({time.time()-t0:.0f}s)', flush=True)

    train_dl = DataLoader(train_ds, batch_size=hp['batch_size'], shuffle=True, num_workers=0,
                          collate_fn=my_collate_fn_baseline, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=hp['batch_size'], shuffle=False, num_workers=0,
                        collate_fn=my_collate_fn_baseline)
    joblib.dump(scaler, os.path.join(ckpt_dir, 'label_scaler'))

    model = load_model(args)
    print(f'  Params: {sum(p.numel() for p in model.parameters()):,}', flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=hp['learning_rate'], weight_decay=0.0)
    criterion = nn.MSELoss()

    best_val = float('inf')
    best_state = None
    best_epoch = -1
    bad_epochs = 0
    history = []

    for epoch in range(EPOCHS):
        model.train()
        tl, nb = 0.0, 0
        for batch in train_dl:
            bd = list(batch)
            x = bd[0].float().to(DEVICE)
            mk = bd[1].float().to(DEVICE)
            y = bd[2].float().to(DEVICE).squeeze(-1)
            opt.zero_grad()
            out = model(x, mk).squeeze(-1)
            loss = criterion(out, y)
            if torch.isnan(loss):
                print(f'  NaN at epoch {epoch}! abort', flush=True)
                return
            loss.backward()
            opt.step()
            tl += loss.item()
            nb += 1

        val_mape = evaluate(model, val_dl, scaler)
        improved = val_mape < best_val
        if improved:
            best_val = val_mape
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1

        history.append({'epoch': epoch, 'train_loss': tl / nb if nb else float('nan'),
                        'val_mape': val_mape})
        if epoch == 0 or (epoch + 1) % 10 == 0 or improved:
            print(f'  Ep {epoch+1:3d}: loss={tl/nb if nb else 0:.4f} val_mape={val_mape:.4f} '
                  f'best={best_val:.4f}@{best_epoch+1}', flush=True)

        if epoch + 1 >= args.least_epochs and bad_epochs >= args.patience:
            print(f'  Early stop at epoch {epoch+1} (patience {args.patience})', flush=True)
            break

    model.load_state_dict(best_state)
    torch.save({'model_state_dict': model.state_dict(), 'val_mape': best_val,
                'epoch': best_epoch}, os.path.join(ckpt_dir, 'pytorch_model.bin'))
    with open(os.path.join(ckpt_dir, 'history.json'), 'w') as f:
        json.dump(history, f)
    print(f'  Done: best_val_mape={best_val:.4f} @ epoch {best_epoch+1}', flush=True)


if __name__ == '__main__':
    assert torch.cuda.is_available(), 'CUDA unavailable'
    print(f'GPU: {torch.cuda.get_device_name(0)} | output: {CKPT_ROOT}', flush=True)
    for mname in ('CPMLP', 'CPGRU', 'CPLSTM', 'CPTransformer'):
        t0 = time.time()
        try:
            train_one(mname)
            print(f'[elapsed {time.time()-t0:.0f}s]', flush=True)
        except Exception as e:
            print(f'!! {mname} training failed: {type(e).__name__}: {e}', flush=True)
    print('T3: all training runs finished.', flush=True)

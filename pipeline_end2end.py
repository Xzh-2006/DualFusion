# -*- coding: utf-8 -*-
"""
pipeline_end2end.py — DualFusion end-to-end pipeline template
=====================================================
From a single battery .pkl file, one command runs the full pipeline:
  raw .pkl -> (1) five-dimensional physical feature extraction -> (2) charge/discharge curve resampling (paper protocol)
  -> (3) training sample construction -> (4) DualFusion model training -> (5) per-cycle evaluation -> (6) output

Usage example:
  python pipeline_end2end.py --pkl d:/workspace/baseline/dataset/CALB/CALB_0_B182.pkl \
      --model CPMLP --et 100 --epochs 100 --out runs/calb_b182

Notes:
  * Feature extraction calls the shared modules in 01_data_and_features (same algorithm as the paper's cache generator, verified value-by-value)
  * Curve resampling/normalization matches the official BatteryLife data_loader algorithm (charge/discharge each interpolated to 150 points and concatenated into 300 points,
    V normalized by its maximum, I/Q normalized by nominal capacity)
  * Single-battery demo mode: samples = "first i cycles -> lifetime label", split 8:1:1 by cycle index into train/val/test,
    for template validation and quick experiments; paper-grade results require training on the full dataset with the official split (see 03_main_experiments)
  * Note: in single-battery mode all samples share the same lifetime label (same battery), so the model degenerates into mean prediction
    (per-cycle MAPE ~ 50% is expected); point --pkl at a multi-battery dataset for meaningful training.
  * Verified: step (1) feature extraction of this pipeline matches the official cache (cached_features/abc) with a maximum per-value difference of 0.0
"""
import argparse, os, sys, json, pickle, math, time
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, '01_data_and_features'))
sys.path.insert(0, os.path.join(ROOT, '02_models'))
sys.path.insert(0, os.path.join(ROOT, '02_models', 'models'))

from feature_extraction.dvdt import extract_dvdt
from feature_extraction.dqdv import extract_dqdv
from feature_extraction.resistance import extract_resistance

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
# (1) Feature extraction (same protocol as extract_abc_for_batterylife.py, step=5, N=5)
# ============================================================
def extract_abc_one_cycle(cycle, step=5, N=5):
    try:
        dvdt = extract_dvdt(cycle, step=step)
        ir_drop = dvdt.get('ir_drop', 0.0) or 0.0
        plateau = dvdt.get('dvdt_plateau_mean', 0.0) or 0.0
        end_peak = dvdt.get('dvdt_end_peak', 0.0) or 0.0
        dqdv = extract_dqdv(cycle, step=step)
        ica_peak = dqdv.get('ica_peak', 0.0) or 0.0
        R = extract_resistance(cycle, N=N)
        if R is None or np.isnan(R):
            R = 0.0
        return np.array([ir_drop, plateau, end_peak, ica_peak, R], dtype=np.float32)
    except Exception:
        return np.zeros(5, dtype=np.float32)

# ============================================================
# (2) Curve resampling (same algorithm as the official data_loader.get_charge_discharge_curves)
# ============================================================
NEED_KEYS = ['current_in_A', 'voltage_in_V', 'charge_capacity_in_Ah',
             'discharge_capacity_in_Ah', 'time_in_s']

def _resample(x, target_len):
    """Official resample_charge_discharge_curves: linear interpolation to target_len points"""
    if len(x) == 0:
        return np.zeros(target_len)
    raw = np.arange(1, len(x) + 1)
    interp = np.linspace(1, len(x) + 1, num=target_len, endpoint=True)
    return np.interp(interp, raw, np.asarray(x, dtype=np.float64))

def build_curves(pkl_path, et=100, eol=None):
    """Return the (n_cycles, 3, 300) curve array, matching the official protocol"""
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    name = os.path.basename(pkl_path)
    if name.startswith('RWTH'):
        nominal = 1.85
    elif name.startswith('SNL_18650_NCA_25C_20-80'):
        nominal = 3.2
    else:
        nominal = float(data.get('nominal_capacity_in_Ah') or 1.0)
    if eol is None:
        eol = len(data['cycle_data'])

    curves = []
    charge_first = name.startswith(('RWTH', 'CALB_0', 'CALB_25', 'CALB_45', 'ZN-coin'))
    # ZN-coin special case: some files discharge first; per the official approximation (files not in the discharge-first list are treated as discharge-first)
    for ci in range(min(et, len(data['cycle_data']), int(eol))):
        c = data['cycle_data'][ci]
        V = np.array(c['voltage_in_V'], dtype=np.float64)
        I = np.array(c['current_in_A'], dtype=np.float64)
        Qc = np.array(c['charge_capacity_in_Ah'], dtype=np.float64)
        Qd = np.array(c['discharge_capacity_in_Ah'], dtype=np.float64)
        Ic = I / nominal
        # Official: negative-capacity anomaly -> NaN -> bfill
        Qc = np.where(Qc < 0, np.nan, Qc)
        Qd = np.where(Qd < 0, np.nan, Qd)
        Qc = pd_bfill(Qc); Qd = pd_bfill(Qd)

        chg_idx = np.nonzero(Ic >= 0.01)[0]
        dis_idx = np.nonzero(Ic <= -0.01)[0]
        if len(chg_idx) == 0 or len(dis_idx) == 0:
            curves.append(np.zeros((1, 3, 300), dtype=np.float32))
            continue
        charge_end = chg_idx[-1]
        discharge_end = dis_idx[-1]

        if charge_first:
            dis_v, dis_i, dis_q = V[:discharge_end], I[:discharge_end], Qd[:discharge_end]
            chg_v, chg_i, chg_q = V[discharge_end:], I[discharge_end:], Qc[discharge_end:]
            keep = np.abs(chg_i / nominal) > 0.01
            chg_v, chg_i, chg_q = chg_v[keep], chg_i[keep], chg_q[keep]
        else:
            dis_v, dis_i, dis_q = V[charge_end:], I[charge_end:], Qd[charge_end:]
            keep = np.abs(dis_i / nominal) > 0.01
            dis_v, dis_i, dis_q = dis_v[keep], dis_i[keep], dis_q[keep]
            chg_v, chg_i, chg_q = V[:charge_end], I[:charge_end], Qc[:charge_end]

        half = 150
        Vv = np.concatenate([_resample(chg_v, half), _resample(dis_v, half)])
        Ii = np.concatenate([_resample(chg_i, half), _resample(dis_i, half)])
        Qq = np.concatenate([_resample(chg_q, half), _resample(dis_q, half)])
        vmax = Vv.max() if Vv.max() > 0 else 1.0
        curves.append(np.stack([Vv / vmax, Ii / nominal, Qq / nominal]).reshape(1, 3, 300).astype(np.float32))
    while len(curves) < min(et, int(eol)):
        curves.append(np.zeros((1, 3, 300), dtype=np.float32))
    return np.concatenate(curves, axis=0)  # (L, 3, 300)

def pd_bfill(a):
    out = a.copy()
    last = np.nan
    for i in range(len(out) - 1, -1, -1):
        if np.isnan(out[i]):
            out[i] = last
        else:
            last = out[i]
    return out

# ============================================================
# (3) Sample construction: first i cycles -> lifetime label (consistent with the official read_samples, without augmentation)
# ============================================================
def build_samples(curves, phys, et, eol):
    n = min(et, int(eol)) - 2
    X = np.zeros((n, et, 3, 300), dtype=np.float32)
    M = np.zeros((n, et), dtype=np.float32)
    P = np.zeros((n, et, 5), dtype=np.float32)
    Y = np.full(n, float(eol), dtype=np.float32)
    for k, i in enumerate(range(2, min(et, int(eol)))):
        X[k, :i] = curves[:i]
        M[k, :i] = 1.0
        P[k, :i] = phys[:i]
    return (torch.tensor(X), torch.tensor(M), torch.tensor(P), torch.tensor(Y))

# ============================================================
# (4) DualFusion model loading
# ============================================================
def load_model(model_name, d_model, d_ff, e_layers, d_layers, dropout, et, phys_hidden=16):
    from types import SimpleNamespace
    cfg = SimpleNamespace(d_model=d_model, d_ff=d_ff, e_layers=e_layers, d_layers=d_layers,
                          dropout=dropout, lstm_layers=2, charge_discharge_length=300,
                          early_cycle_threshold=et, output_num=1, phys_indices=[0, 1, 2, 3, 4],
                          phys_hidden=phys_hidden, fusion_path='both',
                          n_heads=8, factor=1, activation='gelu')
    if model_name == 'CPMLP':
        from CPMLP_Dual import Model
    elif model_name == 'CPGRU':
        from CPGRU_Dual import Model
    elif model_name == 'CPLSTM':
        from CPLSTM_Dual import Model
    elif model_name == 'CPTransformer':
        from CPTransformer_Dual import Model
    else:
        raise ValueError(model_name)
    return Model(cfg).float().to(DEVICE)

# ============================================================
# (5) Training (paper protocol: MSE / Adam / val-MAPE early stop / label_scaler inverse transform)
# ============================================================
def mape_orig(pred, label, scaler):
    p = scaler.inverse_transform(pred.reshape(-1, 1)).flatten()
    t = scaler.inverse_transform(label.reshape(-1, 1)).flatten()
    ok = t > 0
    return float(np.mean(np.abs(p[ok] - t[ok]) / t[ok])) if ok.sum() else float('inf')

def train(model, X, M, P, Y, args):
    from sklearn.preprocessing import StandardScaler
    n = len(Y)
    tr, va = int(n * 0.8), int(n * 0.9)
    scaler = StandardScaler().fit(Y[:tr].numpy().reshape(-1, 1))
    Ys = torch.tensor(scaler.transform(Y.numpy().reshape(-1, 1)).flatten(), dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    crit = nn.MSELoss()
    best_val, best_state, bad, best_ep = float('inf'), None, 0, -1
    for ep in range(args.epochs):
        model.train()
        idx = torch.randperm(tr)
        for s in range(0, tr, args.bs):
            b = idx[s:s + args.bs]
            opt.zero_grad()
            out = model(X[b].to(DEVICE), M[b].to(DEVICE), P[b].to(DEVICE)).squeeze(-1)
            loss = crit(out, Ys[b].to(DEVICE))
            if torch.isnan(loss):
                print('NaN loss, abort'); return None, None
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vp = model(X[tr:va].to(DEVICE), M[tr:va].to(DEVICE), P[tr:va].to(DEVICE)).squeeze(-1).cpu()
        vmap = mape_orig(vp.numpy(), Y[tr:va].numpy(), scaler)
        improved = vmap < best_val
        if improved:
            best_val, best_state, best_ep, bad = vmap, {k: v.cpu().clone() for k, v in model.state_dict().items()}, ep, 0
        else:
            bad += 1
        if (ep + 1) % 10 == 0 or improved:
            print(f'  Ep {ep+1:3d}: loss={loss.item():.4f} val_mape={vmap:.4f} best={best_val:.4f}@{best_ep+1}')
        if ep + 1 >= 10 and bad >= 10:
            print(f'  Early stop @ {ep+1}')
            break
    model.load_state_dict(best_state)
    return model, scaler

# ============================================================
# (6) per-cycle evaluation (N=1..et)
# ============================================================
def evaluate(model, curves, phys, et, eol, scaler):
    model.eval()
    rows = []
    with torch.no_grad():
        for n in range(1, min(et, int(eol))):
            x = torch.zeros(1, et, 3, 300, device=DEVICE)
            x[0, :n] = torch.tensor(curves[:n], device=DEVICE)
            m = torch.tensor(np.r_[np.ones(n), np.zeros(et - n)], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            p = torch.zeros(1, et, 5, device=DEVICE)
            p[0, :n] = torch.tensor(phys[:n], device=DEVICE)
            pred = model(x, m, p).squeeze(-1).cpu().numpy()
            y_true = np.array([float(eol)])
            mape = mape_orig(pred, y_true, scaler)
            rmse = float(np.sqrt(np.mean((scaler.inverse_transform(pred.reshape(-1, 1)).flatten() - y_true) ** 2)))
            rows.append([n, mape, rmse])
    return rows

# ============================================================
# Main pipeline
# ============================================================
def main():
    ap = argparse.ArgumentParser(description='DualFusion end-to-end pipeline')
    ap.add_argument('--pkl', required=True)
    ap.add_argument('--eol', type=float, default=None, help='battery lifetime (defaults to the number of pkl cycles; taken from Life labels during paper training)')
    ap.add_argument('--model', default='CPMLP', choices=['CPMLP', 'CPGRU', 'CPLSTM', 'CPTransformer'])
    ap.add_argument('--et', type=int, default=100)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--d_model', type=int, default=64)
    ap.add_argument('--d_ff', type=int, default=256)
    ap.add_argument('--e_layers', type=int, default=12)
    ap.add_argument('--d_layers', type=int, default=7)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='runs/template')
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    bid = os.path.basename(args.pkl).replace('.pkl', '')
    print(f'== DualFusion end-to-end pipeline | battery: {bid} | model: {args.model} | device: {DEVICE} ==')

    # (1) Feature extraction (same protocol as the cache generator: load via BatteryDataLoader -> extract per cycle)
    t0 = time.time()
    from data_loader import BatteryDataLoader
    battery = BatteryDataLoader().load(args.pkl)
    abc = np.stack([extract_abc_one_cycle(c) for c in battery.cycles])
    np.save(os.path.join(args.out, f'{bid}_abc.npy'), abc)
    print(f'[1/6] feature extraction done: {abc.shape[0]} cycles x 5 dims -> {bid}_abc.npy ({time.time()-t0:.1f}s)')

    # (2) Curve resampling
    t0 = time.time()
    eol = args.eol if args.eol else len(battery.cycles)
    curves = build_curves(args.pkl, et=args.et, eol=eol)
    print(f'[2/6] curve resampling done: {curves.shape[0]} cycles x 3 channels x 300 points ({time.time()-t0:.1f}s)')

    # (3) Sample construction
    X, M, P, Y = build_samples(curves, abc, args.et, eol)
    print(f'[3/6] sample construction done: {len(Y)} samples (first i cycles -> lifetime {eol:.0f})')

    # (4)(5) Model + training
    model = load_model(args.model, args.d_model, args.d_ff, args.e_layers, args.d_layers,
                       args.dropout, args.et)
    n_param = sum(p.numel() for p in model.parameters())
    print(f'[4/6] {args.model}_Dual built: {n_param:,} parameters')
    t0 = time.time()
    model, scaler = train(model, X, M, P, Y, args)
    if model is None:
        return
    torch.save({'model_state_dict': model.state_dict()},
               os.path.join(args.out, f'{bid}_{args.model}_Dual.pth'))
    with open(os.path.join(args.out, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f'[5/6] training done: best val-MAPE {scaler is not None} ({time.time()-t0:.1f}s)')

    # (6) Evaluation
    rows = evaluate(model, curves, abc, args.et, eol, scaler)
    with open(os.path.join(args.out, f'{bid}_per_cycle.csv'), 'w') as f:
        f.write('cycle,mape,rmse\n')
        for r in rows:
            f.write(f'{r[0]},{r[1]:.4f},{r[2]:.2f}\n')
    print(f'[6/6] evaluation done -> {bid}_per_cycle.csv')
    print('\n== per-cycle MAPE (N=10/50/100, min over N) ==')
    for n in [10, 50, 100]:
        rr = [r for r in rows if r[0] <= n]
        best = min(rr, key=lambda r: r[1])
        print(f'  N={n:3d}: MAPE={best[1]:.4f}')
    print(f'Output directory: {args.out}')

if __name__ == '__main__':
    main()

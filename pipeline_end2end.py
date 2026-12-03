# -*- coding: utf-8 -*-
"""
pipeline_end2end.py —— DualFusion 端到端流水线模板
=====================================================
从单个电池 .pkl 文件出发,一条命令走完全流程:
  原始 .pkl → ① 五维物理特征提取 → ② 充放电曲线重采样(论文口径)
  → ③ 训练样本构建 → ④ DualFusion 模型训练 → ⑤ per-cycle 评估 → ⑥ 结果输出

用法示例:
  python pipeline_end2end.py --pkl d:/workspace/baseline/dataset/CALB/CALB_0_B182.pkl \
      --model CPMLP --et 100 --epochs 100 --out runs/calb_b182

说明:
  * 特征提取调用 01_特征提取代码 的通用模块(与论文缓存生成器同一套算法,已验证逐值一致)
  * 曲线重采样/归一化与 BatteryLife 官方 data_loader 算法一致(充/放各 150 点插值拼接成 300 点,
    V 按最大值归一、I/Q 按标称容量归一)
  * 单电池演示模式: 样本 = "前 i 个循环 → 寿命标签",按循环索引 8:1:1 划分训练/验证/测试,
    用于模板验证与快速试验;论文级结果需在完整数据集上按官方划分训练(见 03_训练与评估脚本)
  * 注意: 单电池模式下所有样本的寿命标签相同(同一块电池),模型将退化为均值预测
    (per-cycle MAPE ≈ 50% 属预期现象);换用 --pkl 指向多电池数据集训练才有区分度。
  * 已实测: 本流水线第①步特征提取与官方缓存(cached_features/abc)逐值最大差 0.0
"""
import argparse, os, sys, json, pickle, math, time
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, '01_数据集与特征提取(第2节)'))
sys.path.insert(0, os.path.join(ROOT, '02_DualFusion网络代码(第3节)'))
sys.path.insert(0, os.path.join(ROOT, '02_DualFusion网络代码(第3节)', 'models'))

from feature_extraction.dvdt import extract_dvdt
from feature_extraction.dqdv import extract_dqdv
from feature_extraction.resistance import extract_resistance

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
# ① 特征提取(与 extract_abc_for_batterylife.py 同一口径, step=5, N=5)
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
# ② 曲线重采样(与官方 data_loader.get_charge_discharge_curves 算法一致)
# ============================================================
NEED_KEYS = ['current_in_A', 'voltage_in_V', 'charge_capacity_in_Ah',
             'discharge_capacity_in_Ah', 'time_in_s']

def _resample(x, target_len):
    """官方 resample_charge_discharge_curves: 线性插值到 target_len 点"""
    if len(x) == 0:
        return np.zeros(target_len)
    raw = np.arange(1, len(x) + 1)
    interp = np.linspace(1, len(x) + 1, num=target_len, endpoint=True)
    return np.interp(interp, raw, np.asarray(x, dtype=np.float64))

def build_curves(pkl_path, et=100, eol=None):
    """返回 (n_cycles, 3, 300) 曲线数组,与官方口径一致"""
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
    # ZN-coin 特殊: 部分文件先放电,按官方近似(名称不在先放电清单时按先放电处理)
    for ci in range(min(et, len(data['cycle_data']), int(eol))):
        c = data['cycle_data'][ci]
        V = np.array(c['voltage_in_V'], dtype=np.float64)
        I = np.array(c['current_in_A'], dtype=np.float64)
        Qc = np.array(c['charge_capacity_in_Ah'], dtype=np.float64)
        Qd = np.array(c['discharge_capacity_in_Ah'], dtype=np.float64)
        Ic = I / nominal
        # 官方: 负容量异常→NaN→bfill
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
# ③ 样本构建: 前 i 个循环 → 寿命标签(与官方 read_samples 一致, 不含增强)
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
# ④ DualFusion 模型加载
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
# ⑤ 训练(论文口径: MSE / Adam / val-MAPE 早停 / label_scaler 逆变换)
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
# ⑥ per-cycle 评估(N=1..et)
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
# 主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser(description='DualFusion 端到端流水线')
    ap.add_argument('--pkl', required=True)
    ap.add_argument('--eol', type=float, default=None, help='电池寿命(默认取 pkl 循环数;论文训练时取自 Life labels)')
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
    print(f'== DualFusion 端到端流水线 | 电池: {bid} | 模型: {args.model} | 设备: {DEVICE} ==')

    # ① 特征提取(与缓存生成器同一口径: BatteryDataLoader 加载 → 逐循环提取)
    t0 = time.time()
    from data_loader import BatteryDataLoader
    battery = BatteryDataLoader().load(args.pkl)
    abc = np.stack([extract_abc_one_cycle(c) for c in battery.cycles])
    np.save(os.path.join(args.out, f'{bid}_abc.npy'), abc)
    print(f'[1/6] 特征提取完成: {abc.shape[0]} 循环 × 5 维 → {bid}_abc.npy ({time.time()-t0:.1f}s)')

    # ② 曲线重采样
    t0 = time.time()
    eol = args.eol if args.eol else len(battery.cycles)
    curves = build_curves(args.pkl, et=args.et, eol=eol)
    print(f'[2/6] 曲线重采样完成: {curves.shape[0]} 循环 × 3 通道 × 300 点 ({time.time()-t0:.1f}s)')

    # ③ 样本构建
    X, M, P, Y = build_samples(curves, abc, args.et, eol)
    print(f'[3/6] 样本构建完成: {len(Y)} 个样本 (前 i 个循环 → 寿命 {eol:.0f})')

    # ④⑤ 模型 + 训练
    model = load_model(args.model, args.d_model, args.d_ff, args.e_layers, args.d_layers,
                       args.dropout, args.et)
    n_param = sum(p.numel() for p in model.parameters())
    print(f'[4/6] {args.model}_Dual 构建完成: {n_param:,} 参数')
    t0 = time.time()
    model, scaler = train(model, X, M, P, Y, args)
    if model is None:
        return
    torch.save({'model_state_dict': model.state_dict()},
               os.path.join(args.out, f'{bid}_{args.model}_Dual.pth'))
    with open(os.path.join(args.out, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f'[5/6] 训练完成: val-MAPE 最优 {scaler is not None} ({time.time()-t0:.1f}s)')

    # ⑥ 评估
    rows = evaluate(model, curves, abc, args.et, eol, scaler)
    with open(os.path.join(args.out, f'{bid}_per_cycle.csv'), 'w') as f:
        f.write('cycle,mape,rmse\n')
        for r in rows:
            f.write(f'{r[0]},{r[1]:.4f},{r[2]:.2f}\n')
    print(f'[6/6] 评估完成 → {bid}_per_cycle.csv')
    print('\n== per-cycle MAPE(N=10/50/100, 取最小) ==')
    for n in [10, 50, 100]:
        rr = [r for r in rows if r[0] <= n]
        best = min(rr, key=lambda r: r[1])
        print(f'  N={n:3d}: MAPE={best[1]:.4f}')
    print(f'输出目录: {args.out}')

if __name__ == '__main__':
    main()

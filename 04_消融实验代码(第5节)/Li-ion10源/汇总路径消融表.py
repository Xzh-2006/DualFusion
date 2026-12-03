# -*- coding: utf-8 -*-
"""
11.17 补充实验 T5 —— 路径消融汇总表（Li-ion 10 源口径，对比论文报告基线）
=====================================================================
与论文第五节其余三个数据集（Zn-ion/Na-ion/CALB）同口径：
主对比 = BatteryLife 论文报告基线（CPMLP 0.179 / CPGRU 0.189 / CPLSTM 0.196 / CPT 0.184），
不对比自建新纯基线（用户 2026-11-19 拍板）。

读入：
  1) 结果/eval_csv/newabl_ABCV2_EMB/*/summary_vs_paper_mape_*.csv（仅 EmbedAdd，10 源）
  2) 结果/eval_csv/newabl_ABCV2_LATE/*/summary_vs_paper_mape_*.csv（仅 LateFusion，10 源）
  3) 结果/eval_csv/dual1117_ABCV2/*/summary_vs_paper_mape_*.csv（DualFusion = 11.17 主实验 T2 权重）
输出：结果/路径消融汇总_10源.csv + 路径消融汇总_10源.md
口径：N=100 池化 MAPE（= 逐电池 APE 均值，已与 11.17 逐电池口径核对一致，n=109）。
"""
import os, csv, glob

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, '..', '结果'))
PAPER = {'CPMLP': 0.179, 'CPGRU': 0.189, 'CPLSTM': 0.196, 'CPTransformer': 0.184}
MODELS = ['CPMLP', 'CPGRU', 'CPLSTM', 'CPTransformer']


def read_summary(csv_path):
    rows = {}
    with open(csv_path, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['dataset'] != 'MIX_large':
                continue
            rows[(r['model'], r['feat'])] = float(r['mape'])
    return rows


def collect(rootkey_tag):
    """合并三个族系组目录的 summary（只取 feat=ABC 行），返回 {model: mape}"""
    out = {}
    base = os.path.join(RES, 'eval_csv', rootkey_tag)
    for group in ('li2pn', 'newpn', 'newnopn'):
        for f in glob.glob(os.path.join(base, group, 'summary_vs_paper_mape_*.csv')):
            for k, v in read_summary(f).items():
                if k[1] == 'ABC':
                    out[k[0]] = v
    return out


def main():
    emb = collect('newabl_ABCV2_EMB')
    late = collect('newabl_ABCV2_LATE')
    dual = collect('dual1117_ABCV2')

    rows = []
    for variant in ['仅EmbedAdd', '仅LateFusion', 'DualFusion']:
        src = {'仅EmbedAdd': emb, '仅LateFusion': late, 'DualFusion': dual}[variant]
        for m in MODELS:
            mape = src.get(m)
            if mape is None:
                print(f'  !! 缺失: {m} / {variant}')
                continue
            rel_paper = (mape - PAPER[m]) / PAPER[m] * 100
            rows.append({
                '变体': variant, '模型': m, 'MAPE_10源': round(mape, 4),
                '论文基线': PAPER[m], '相对变化_pct': round(rel_paper, 1),
                '判定': '超基线' if mape < PAPER[m] else '未超',
            })

    csv_out = os.path.join(RES, '路径消融汇总_10源.csv')
    with open(csv_out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [
        '# 11.17 路径消融汇总（Li-ion 10 源，去 ISU_ILCC + MICH_EXP）',
        '',
        '协议：混源 MIX_large 10源（359/114/112），ABC 特征固定，s42，100 轮上限，',
        'val-MAPE 逆变换早停 10/10，N=100 池化 MAPE。',
        '对比 = BatteryLife 论文报告基线（与 Zn-ion/Na-ion/CALB 同口径）。',
        '',
        '| 变体 | 模型 | MAPE(10源) | 论文基线 | 相对变化 | 判定 |',
        '|---|---|---|---|---|---|',
    ]
    for r in rows:
        lines.append(
            f"| {r['变体']} | {r['模型']} | {r['MAPE_10源']} | {r['论文基线']} | "
            f"{r['相对变化_pct']:+}% | {r['判定']} |")
    n = {v: sum(1 for r in rows if r['变体'] == v and r['判定'] == '超基线')
         for v in ['仅EmbedAdd', '仅LateFusion', 'DualFusion']}
    lines.append('')
    lines.append(f"超论文基线计数：EmbedAdd {n['仅EmbedAdd']}/4、LateFusion {n['仅LateFusion']}/4、"
                 f"DualFusion {n['DualFusion']}/4（合计 {sum(n.values())}/12）")
    md_out = os.path.join(RES, '路径消融汇总_10源.md')
    with open(md_out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'\n已写出: {csv_out}')
    print(f'已写出: {md_out}')


if __name__ == '__main__':
    main()

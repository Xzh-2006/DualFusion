#!/bin/bash
# 方法消融全量训练队列 — CALB(22 runs/变体, 共 44 runs)
# 变体: 仅EmbedAdd(tag EMB) / 仅LateFusion(tag LATE); 配置与 8.23 ABC 完全一致(参数.md 第四节)
# 断点续跑: 已完成的 checkpoint 自动 SKIP
PY=d:/workspace/batterylife/env/Scripts/python.exe
TRAIN=d:/workspace/batterylife/train_phys_final.py
LOG=d:/workspace/batterylife/logs_ablation_calb.txt
MARKER=d:/workspace/batterylife/ablation_marker_calb.done
cd d:/workspace/baseline/BatteryLife || exit 1
rm -f "$MARKER"
echo "=== $(date) CALB ablation queue start ===" >> "$LOG"
run() { echo "### $*" >> "$LOG"; "$PY" "$TRAIN" "$@" >> "$LOG" 2>&1; }

# ---- 仅 EmbedAdd (tag EMB) ----
run --datasets CALB --models CPMLP --feats ABC --seeds 42 2021 2024 7 1234 99 777 --fusion dual --fusion_path embed --phys_norm --warmup 15 --family old --tag EMB
run --datasets CALB --models CPGRU --feats ABC --seeds 42 2021 2024 7 1234 --fusion dual --fusion_path embed --phys_norm --warmup 15 --family new --tag EMB
run --datasets CALB --models CPLSTM --feats ABC --seeds 42 2021 2024 7 1234 99 777 --fusion dual --fusion_path embed --phys_norm --warmup 15 --family new --tag EMB
run --datasets CALB --models CPTransformer --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path embed --phys_norm --warmup 15 --family cpt2 --tag EMB
# ---- 仅 LateFusion (tag LATE) ----
run --datasets CALB --models CPMLP --feats ABC --seeds 42 2021 2024 7 1234 99 777 --fusion dual --fusion_path late --phys_norm --warmup 15 --family old --tag LATE
run --datasets CALB --models CPGRU --feats ABC --seeds 42 2021 2024 7 1234 --fusion dual --fusion_path late --phys_norm --warmup 15 --family new --tag LATE
run --datasets CALB --models CPLSTM --feats ABC --seeds 42 2021 2024 7 1234 99 777 --fusion dual --fusion_path late --phys_norm --warmup 15 --family new --tag LATE
run --datasets CALB --models CPTransformer --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path late --phys_norm --warmup 15 --family cpt2 --tag LATE

echo "=== $(date) CALB queue done ===" >> "$LOG"
touch "$MARKER"

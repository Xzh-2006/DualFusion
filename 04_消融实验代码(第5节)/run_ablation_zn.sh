#!/bin/bash
# 方法消融全量训练队列 — Zn-ion(12 runs/变体, 共 24 runs, 无 warmup)
PY=d:/workspace/batterylife/env/Scripts/python.exe
TRAIN=d:/workspace/batterylife/train_phys_final.py
LOG=d:/workspace/batterylife/logs_ablation_zn.txt
MARKER=d:/workspace/batterylife/ablation_marker_zn.done
cd d:/workspace/baseline/BatteryLife || exit 1
rm -f "$MARKER"
echo "=== $(date) ZN-coin ablation queue start ===" >> "$LOG"
run() { echo "### $*" >> "$LOG"; "$PY" "$TRAIN" "$@" >> "$LOG" 2>&1; }

# ---- 仅 EmbedAdd (tag EMB) ----
run --datasets ZN-coin --models CPMLP --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path embed --phys_norm --family new --tag EMB
run --datasets ZN-coin --models CPGRU --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path embed --phys_norm --family new --tag EMB
run --datasets ZN-coin --models CPLSTM --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path embed --phys_norm --family new --tag EMB
run --datasets ZN-coin --models CPTransformer --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path embed --phys_norm --family new --tag EMB
# ---- 仅 LateFusion (tag LATE) ----
run --datasets ZN-coin --models CPMLP --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path late --phys_norm --family new --tag LATE
run --datasets ZN-coin --models CPGRU --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path late --phys_norm --family new --tag LATE
run --datasets ZN-coin --models CPLSTM --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path late --phys_norm --family new --tag LATE
run --datasets ZN-coin --models CPTransformer --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path late --phys_norm --family new --tag LATE

echo "=== $(date) ZN-coin queue done ===" >> "$LOG"
touch "$MARKER"

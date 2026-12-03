#!/bin/bash
# 方法消融全量训练队列 — Na-ion(12 runs/变体, 共 24 runs)
PY=d:/workspace/batterylife/env/Scripts/python.exe
TRAIN=d:/workspace/batterylife/train_phys_final.py
LOG=d:/workspace/batterylife/logs_ablation_naion.txt
MARKER=d:/workspace/batterylife/ablation_marker_naion.done
cd d:/workspace/baseline/BatteryLife || exit 1
rm -f "$MARKER"
echo "=== $(date) NAion ablation queue start ===" >> "$LOG"
run() { echo "### $*" >> "$LOG"; "$PY" "$TRAIN" "$@" >> "$LOG" 2>&1; }

# ---- 仅 EmbedAdd (tag EMB) ----
run --datasets NAion --models CPMLP --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path embed --phys_norm --warmup 15 --family new --tag EMB
run --datasets NAion --models CPGRU --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path embed --phys_norm --warmup 15 --family new --tag EMB
run --datasets NAion --models CPLSTM --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path embed --phys_norm --warmup 15 --family new --tag EMB
run --datasets NAion --models CPTransformer --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path embed --phys_norm --warmup 15 --family new --tag EMB
# ---- 仅 LateFusion (tag LATE) ----
run --datasets NAion --models CPMLP --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path late --phys_norm --warmup 15 --family new --tag LATE
run --datasets NAion --models CPGRU --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path late --phys_norm --warmup 15 --family new --tag LATE
run --datasets NAion --models CPLSTM --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path late --phys_norm --warmup 15 --family new --tag LATE
run --datasets NAion --models CPTransformer --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path late --phys_norm --warmup 15 --family new --tag LATE

echo "=== $(date) NAion queue done ===" >> "$LOG"
touch "$MARKER"

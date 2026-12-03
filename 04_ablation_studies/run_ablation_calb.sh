#!/bin/bash
# Method-ablation full training queue — CALB (22 runs/variant, 44 runs total)
# Variants: EmbedAdd only (tag EMB) / LateFusion only (tag LATE); config matches 8.23 ABC exactly (parameter reference file, Section 4)
# Resume support: completed checkpoints are automatically SKIPped
PY=d:/workspace/batterylife/env/Scripts/python.exe
TRAIN=d:/workspace/batterylife/train_phys_final.py
LOG=d:/workspace/batterylife/logs_ablation_calb.txt
MARKER=d:/workspace/batterylife/ablation_marker_calb.done
cd d:/workspace/baseline/BatteryLife || exit 1
rm -f "$MARKER"
echo "=== $(date) CALB ablation queue start ===" >> "$LOG"
run() { echo "### $*" >> "$LOG"; "$PY" "$TRAIN" "$@" >> "$LOG" 2>&1; }

# ---- EmbedAdd only (tag EMB) ----
run --datasets CALB --models CPMLP --feats ABC --seeds 42 2021 2024 7 1234 99 777 --fusion dual --fusion_path embed --phys_norm --warmup 15 --family old --tag EMB
run --datasets CALB --models CPGRU --feats ABC --seeds 42 2021 2024 7 1234 --fusion dual --fusion_path embed --phys_norm --warmup 15 --family new --tag EMB
run --datasets CALB --models CPLSTM --feats ABC --seeds 42 2021 2024 7 1234 99 777 --fusion dual --fusion_path embed --phys_norm --warmup 15 --family new --tag EMB
run --datasets CALB --models CPTransformer --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path embed --phys_norm --warmup 15 --family cpt2 --tag EMB
# ---- LateFusion only (tag LATE) ----
run --datasets CALB --models CPMLP --feats ABC --seeds 42 2021 2024 7 1234 99 777 --fusion dual --fusion_path late --phys_norm --warmup 15 --family old --tag LATE
run --datasets CALB --models CPGRU --feats ABC --seeds 42 2021 2024 7 1234 --fusion dual --fusion_path late --phys_norm --warmup 15 --family new --tag LATE
run --datasets CALB --models CPLSTM --feats ABC --seeds 42 2021 2024 7 1234 99 777 --fusion dual --fusion_path late --phys_norm --warmup 15 --family new --tag LATE
run --datasets CALB --models CPTransformer --feats ABC --seeds 42 2021 2024 --fusion dual --fusion_path late --phys_norm --warmup 15 --family cpt2 --tag LATE

echo "=== $(date) CALB queue done ===" >> "$LOG"
touch "$MARKER"

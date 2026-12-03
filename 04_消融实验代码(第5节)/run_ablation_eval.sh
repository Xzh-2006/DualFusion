#!/bin/bash
# 方法消融评估队列 — 32 组合(16 组合 × EMB/LATE 两变体)
PY=d:/workspace/batterylife/env/Scripts/python.exe
EVAL=d:/workspace/batterylife/eval_phys_final.py
LOG=d:/workspace/batterylife/logs_ablation_eval.txt
cd d:/workspace/baseline/BatteryLife || exit 1
echo "=== $(date) ablation eval queue start ===" > "$LOG"
run() { echo "### $*" >> "$LOG"; "$PY" "$EVAL" "$@" >> "$LOG" 2>&1; }

# ---- CALB (PN, warmup 15) ----
run --select mape --datasets CALB --family old  --phys_norm --warmup 15 --fusion dual --tag EMB  --seeds 42 2021 2024 7 1234 99 777
run --select mape --datasets CALB --family old  --phys_norm --warmup 15 --fusion dual --tag LATE --seeds 42 2021 2024 7 1234 99 777
run --select mape --datasets CALB --family new  --phys_norm --warmup 15 --fusion dual --tag EMB  --seeds 42 2021 2024 7 1234 99 777
run --select mape --datasets CALB --family new  --phys_norm --warmup 15 --fusion dual --tag LATE --seeds 42 2021 2024 7 1234 99 777
run --select mape --datasets CALB --family cpt2 --phys_norm --warmup 15 --fusion dual --tag EMB  --seeds 42 2021 2024
run --select mape --datasets CALB --family cpt2 --phys_norm --warmup 15 --fusion dual --tag LATE --seeds 42 2021 2024
# ---- NAion (PN, warmup 15, 3 seeds) ----
run --select mape --datasets NAion --family new --phys_norm --warmup 15 --fusion dual --tag EMB  --seeds 42 2021 2024
run --select mape --datasets NAion --family new --phys_norm --warmup 15 --fusion dual --tag LATE --seeds 42 2021 2024
# ---- Zn-ion (PN, no warmup, 3 seeds) ----
run --select mape --datasets ZN-coin --family new --phys_norm --fusion dual --tag EMB  --seeds 42 2021 2024
run --select mape --datasets ZN-coin --family new --phys_norm --fusion dual --tag LATE --seeds 42 2021 2024
# ---- Li-ion MIX_large (s42) ----
run --select mape --datasets MIX_large --family li2 --phys_norm --fusion dual --tag EMB  --seeds 42
run --select mape --datasets MIX_large --family li2 --phys_norm --fusion dual --tag LATE --seeds 42
run --select mape --datasets MIX_large --family new --fusion dual --tag EMB  --seeds 42
run --select mape --datasets MIX_large --family new --fusion dual --tag LATE --seeds 42
run --select mape --datasets MIX_large --family new --phys_norm --fusion dual --tag EMB  --seeds 42
run --select mape --datasets MIX_large --family new --phys_norm --fusion dual --tag LATE --seeds 42

echo "=== $(date) ablation eval queue done ===" >> "$LOG"

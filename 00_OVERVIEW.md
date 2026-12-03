# Repository Overview (reorganized 2026-11-23)

This repository archives the code for the DualFusion paper (physics-informed
dual-level fusion on top of the BatteryLife benchmark), organized by paper
section. It contains only the code that runs the experiments and processes
the data; helper scripts used for drafting, PPT slides, and superseded
historical variants are excluded.

## Layout

| Directory | Contents | Paper |
|-----------|----------|-------|
| `01_data_and_features/` | official split loading, curve resampling, five-dim physics feature extraction (per-chemistry voltage windows, abc_v2) | Sec. 2.2 (feature definitions), Sec. 4.1 (datasets) |
| `02_models/` | the four Dual models + Transformer layer dependencies + fusion module | Sec. 3.3–3.5 (fusion modules) |
| `03_main_experiments/` | four-dataset DualFusion training/evaluation + Li-ion 10-source protocol (DualFusion and pure baselines) | Sec. 4.2 (main results), Sec. 4.3 (per-source analysis) |
| `04_ablation_studies/` | ablation chains for three datasets + Li-ion 10-source feature/path ablations | Sec. 5.1/5.2 (ablations) |
| `pipeline_end2end.py` | single-battery end-to-end demo (features → resampling → training → evaluation) | method/experiment demo entry |

## 01_data_and_features

| File | Description |
|------|-------------|
| `data_provider/` | official split reading, curve resampling (150 charge + 150 discharge points concatenated to 300), life-label loading, physics-feature assembly (`data_loader.py` is the current abc_v2 version including the physics-feature computation) |
| `data_loader.py` | `BatteryDataLoader` (.pkl loading and per-cycle structure normalization) |
| `extract_abc_for_batterylife.py` | batch feature-cache generator: walks all dataset .pkl files and extracts the five-dim ABC features per cycle → `cached_features/abc_v2/{battery_id}.npy` |
| `feature_extraction/` | five-dim feature algorithms: `dvdt` (IR drop / plateau mean / end peak), `dqdv` (ICA peak height), `resistance` (internal resistance), `voltage_curve`, `build_dataset`, and `profiles.py` (per-chemistry voltage-window configuration — the core of the feature fix) |

## 02_models

- `models/`: CPMLP_Dual, CPGRU_Dual, CPLSTM_Dual, CPTransformer_Dual (with the `fusion_path` switch: both/embed/late/concat)
- `layers/`: Transformer-family dependencies (Embed, SelfAttention, AutoCorrelation, Conv_Blocks, StandardNorm, etc.)
- `utils/`: training/evaluation helpers (augmentation, metrics, losses, masking, etc.)

## 03_main_experiments

**Four-dataset DualFusion (Table 1 / Fig. 3)**

| File | Description |
|------|-------------|
| `train_phys_final.py` | final training script: four datasets (CALB/NAion/MIX_large/ZN-coin) × four backbones; per-(dataset, model) hyperparameter families (including the Li-ion li2 family), `EARLY_STOP` (MIX_large=(10,10)), val-MAPE early stopping in original units, `tag=ABCV2`. This is the exact version used for the 11.12/11.17 runs. |
| `eval_phys_final_abcv2.py` | evaluation of the abc_v2 weights (dataset-level and per-cycle) |

**Li-ion_10_sources/ (Fig. 4 / Sec. 4.3; training arguments match the paper verbatim)**

| File | Description |
|------|-------------|
| `exclude_isuilcc_michexp.py` | final exclusion patch: removes ISU_ILCC + MICH_EXP from the MIX_large split at runtime (10 sources; 359/114/112) |
| `train_dual_10src.py` | DualFusion retraining, four backbones (final protocol; checkpoints_11_17_no2src) |
| `train_pure_10src.py` | pure-baseline retraining, four backbones (final protocol, same setup) |
| `eval_dual_10src.py` / `eval_pure_10src.py` | per-source, per-cell N=100 evaluation for both sides (436-sample assertion each) |

## 04_ablation_studies

| File | Description |
|------|-------------|
| `run_ablation_calb.sh` / `run_ablation_naion.sh` / `run_ablation_zn.sh` | CALB/Na-ion/Zn-ion fusion ablation chains (EmbedAdd / LateFusion / DualFusion variants) |
| `run_ablation_eval.sh` | evaluation of the three-dataset ablations |
| `Li-ion_10_sources/` | Li-ion ablations (same 10-source protocol as Sec. 4): `train_feat_noISU.py` (A/B/C/ABC feature ablation), `train_path_noISU.py` (EmbedAdd/LateFusion/DualFusion path ablation), `eval_ablation_noISU.py`, `exclude_isuilcc_michexp.py` |

## Final data protocol (as fixed in the paper)

- Li-ion evaluation protocol = 10 sources (ISU_ILCC and MICH_EXP removed; 359 train / 114 val / 112 test files; 109 test cells × 4 models = 436 samples).
- Training protocol: et=100, seed 42, ABC features, abc_v2 windows, MSE + Adam, up to 100 epochs, val-MAPE (inverse-transformed) early stopping with least_epochs/patience 10/10.
- Final weights (8 checkpoints): `checkpoints_11_17_no2src/` (distributed separately, see README); `checkpoints_phys_final_abcv2/` is the historical 12-source version kept as robustness evidence.

## External dependencies (not vendored; see README for setup)

- Python environment dependencies: `requirements.txt`.
- Data: BatteryLife processed datasets (Hugging Face / Zenodo links in the README).
- Baseline code: the official BatteryLife repository (the scripts import it via `sys.path`).
- Feature cache: `cached_features/abc_v2/` (regenerable with `01_data_and_features/extract_abc_for_batterylife.py`).

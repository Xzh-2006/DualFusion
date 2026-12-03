# DualFusion: Degradation-Informed Dual-Level Fusion for Early Battery Cycle-Life Prediction

Official code, processed physics features, and pretrained checkpoints for the DualFusion paper.

> **Paper status:** in submission. The final citation will be added here upon acceptance.
> A per-file overview of the repository is available in [00_OVERVIEW.md](00_OVERVIEW.md).

## Overview

DualFusion predicts the **total cycle life of a battery from early-cycle data** (the first 100 cycles), evaluated across four battery chemistries: **Li-ion** (10 public sources), **Na-ion**, **Zn-ion**, and **LFP** (CALB).

Key ideas:

- **Physics features (ABC)** — five per-cycle, degradation-informed features are extracted from raw cycling curves: IR drop, dV/dt plateau mean, dV/dt end-of-discharge peak, ICA (dQ/dV) peak height, and internal resistance R. Feature windows are configured per chemistry system in [`profiles.py`](01_data_and_features/feature_extraction/profiles.py).
- **Dual-level fusion** — the physics features are injected twice into each backbone: *EmbedAdd* (a per-cycle physics embedding added into the temporal embedding) and *LateFusion* (a pooled physics vector concatenated at the prediction head). `fusion_path ∈ {both, embed, late, concat}` selects the fusion variants used in the ablation study.
- **Four backbones** — CPMLP, CPGRU, CPLSTM, CPTransformer, all sharing the same DualFusion structure.

## Repository structure

| Path | Contents | Paper |
|------|----------|-------|
| [`01_data_and_features/`](01_data_and_features/) | dataset loading, curve resampling (300-point charge/discharge), five-dim physics feature extraction, feature-cache generator | Sec. 2.2, 4.1 |
| [`02_models/`](02_models/) | the four Dual models, Transformer layer dependencies, `fusion.py` | Sec. 3.3–3.5 |
| [`03_main_experiments/`](03_main_experiments/) | four-dataset training/evaluation + Li-ion 10-source protocol (DualFusion and pure baselines) | Sec. 4 |
| [`04_ablation_studies/`](04_ablation_studies/) | ablation chains for CALB/Na-ion/Zn-ion + Li-ion 10-source feature/path ablations | Sec. 5 |
| [`pipeline_end2end.py`](pipeline_end2end.py) | single-battery end-to-end demo (features → resampling → training → evaluation) | Quick start |

## Datasets

### Raw data — download separately, not in this repo

Raw cycle data comes from the [BatteryLife benchmark](https://dl.acm.org/doi/10.1145/3711896.3737372) (Tan et al., KDD '25), which integrates and standardizes 16 public battery datasets. The full benchmark is ~80 GB and the subset used by this paper is ~30 GB — too large for GitHub, so raw `.pkl` files are **not** committed here. Download the processed datasets from either source and place them under `data/dataset/`:

1. Hugging Face: <https://huggingface.co/datasets/Hongwxx/BatteryLife_processed> (see also the BatteryLife [data download tutorial](https://github.com/Ruifeng-Tan/BatteryLife/blob/main/assets/Data_download.md))
2. Zenodo: <https://zenodo.org/records/19688272>

Expected layout:

```
data/dataset/
├── CALB/  NA-ion/  ZN-coin/                          # other chemistry groups
├── CALCE/  HNEI/  HUST/  MATR/  MICH/  RWTH/  SNL/   # Li-ion sources
├── Stanford/  Tongji/  UL_PUR/  XJTU/
├── ISU_ILCC/  MICH_EXP/                              # excluded by the final protocol
└── Life labels/                                      # ground-truth cycle-life labels
```

### Li-ion: the 10-source final protocol

The final paper protocol uses 10 public Li-ion sources. `ISU_ILCC` and `MICH_EXP` are removed at runtime by [`exclude_isuilcc_michexp.py`](03_main_experiments/Li-ion_10_sources/exclude_isuilcc_michexp.py) (data-quality audit; see the paper for rationale). Official split after exclusion: **585 cells = 359 train / 114 val / 112 test**.

| Source | train | val | test | total |
|--------|------:|----:|-----:|------:|
| CALCE | 9 | 2 | 2 | 13 |
| HNEI | 9 | 3 | 2 | 14 |
| HUST | 47 | 15 | 15 | 77 |
| MATR | 102 | 34 | 33 | 169 |
| MICH | 24 | 8 | 8 | 40 |
| RWTH | 30 | 9 | 9 | 48 |
| SNL | 30 | 10 | 10 | 50 |
| Stanford | 25 | 8 | 8 | 41 |
| Tongji (1/2/3) | 66 | 21 | 21 | 108 |
| UL-PUR | 2 | 0 | 0 | 2 |
| XJTU | 15 | 4 | 4 | 23 |
| **Total** | **359** | **114** | **112** | **585** |

UL-PUR has no official val/test split, so per-source evaluation covers the other **10 sources** (109 test cells × 4 models = 436 samples).

### Other chemistry groups

| Group | Chemistry | Notes |
|-------|-----------|-------|
| CALB | LFP | official BatteryLife split |
| NA-ion | sodium-ion | official BatteryLife split |
| ZN-coin | zinc-ion | official BatteryLife split |

### Physics feature cache

`data/cached_features/abc_v2/{battery_id}.npy` holds the per-cycle 5-dim ABC features for every battery (~39 MB in total; one file per cell). It is small, so we recommend committing it to the repo. To regenerate it, edit the `dataset_root` in [`extract_abc_for_batterylife.py`](01_data_and_features/extract_abc_for_batterylife.py) and run:

```bash
python "01_data_and_features/extract_abc_for_batterylife.py"
```

## Setup

1. **Python 3.10+** with PyTorch (the original environment used Python 3.13 / torch 2.6.0):

   ```bash
   pip install -r requirements.txt
   ```

2. **Clone the BatteryLife benchmark** (MIT license; the data loaders, splits, and base utilities live there):

   ```bash
   git clone https://github.com/Ruifeng-Tan/BatteryLife.git
   ```

3. **Download the datasets** (links above) into `data/dataset/`.

4. **Prepare the feature cache** (above) into `data/cached_features/abc_v2/`.

5. **Update the hardcoded paths** (see below).

## Path configuration (important)

The scripts were archived from the original experimental machine and contain absolute `d:/workspace/...` paths. Search for `d:/workspace` in the `.py` files and update:

| Constant | Where it appears | Set to |
|----------|------------------|--------|
| BatteryLife repo | `sys.path.insert(0, ...)` / `os.chdir(...)` at the top of the `03/` and `04/` scripts | your BatteryLife clone |
| Dataset root | `root_path` in the training scripts | `data/dataset` |
| Feature cache | `_ABC_DIR` in [`01_data_and_features/data_provider/data_loader.py`](01_data_and_features/data_provider/data_loader.py) | `data/cached_features/abc_v2` |
| Checkpoint dirs | `CKPT_ROOT` / `CKPT` in train/eval scripts | wherever you keep weights |
| Output dirs | `OUT_DIR` / `BASE` in eval scripts | wherever you want reports |

## Quick start: single-battery end-to-end demo

```bash
python pipeline_end2end.py --pkl data/dataset/CALB/<any_cell>.pkl \
    --model CPMLP --et 100 --epochs 100 --out runs/demo
```

This runs the full chain on one cell: physics feature extraction → 300-point curve resampling → sample building (first i cycles → life label) → DualFusion training (MSE + Adam, val-MAPE early stopping) → per-cycle evaluation. Outputs: `{cell}_abc.npy`, `{cell}_per_cycle.csv`, model weights, and `args.json`.

> Note: in single-battery mode every sample shares the same life label, so the model degenerates to mean prediction (per-cycle MAPE ≈ 50 % is expected). Use this only to verify the pipeline; paper-level results need the full-dataset scripts below.

## Main experiments (paper Sec. 4)

### Four-dataset DualFusion (Table 1 / Fig. 3)

```bash
python "03_main_experiments/train_phys_final.py" \
    --datasets CALB NAion ZN-coin MIX_large \
    --models CPMLP CPGRU CPLSTM \
    --feats A B C ABC --seeds 42 2021 2024 --tag ABCV2
```

Training protocol (as in the paper): MSE loss + Adam, early stopping on validation MAPE computed in original units (label-scaler inverse transform), `least_epochs`/`patience` per dataset (CALB/NA-ion: 15/12; Li-ion: 10/10), at most 100 epochs. Dataset names: `CALB`, `NAion`, `ZN-coin`, `MIX_large` (Li-ion mixed sources). Hyperparameters per (dataset, model) are hardcoded in the script from the final work-log.

Evaluation:

```bash
python "03_main_experiments/eval_phys_final_abcv2.py"
```

### Li-ion 10-source protocol (Fig. 4 / Sec. 4.3)

| Script | Purpose |
|--------|---------|
| [`train_dual_10src.py`](03_main_experiments/Li-ion_10_sources/train_dual_10src.py) | DualFusion, four backbones, 10-source protocol (applies the exclusion patch automatically) |
| [`train_pure_10src.py`](03_main_experiments/Li-ion_10_sources/train_pure_10src.py) | pure baselines (no physics features), same protocol |
| [`eval_dual_10src.py`](03_main_experiments/Li-ion_10_sources/eval_dual_10src.py) / [`eval_pure_10src.py`](03_main_experiments/Li-ion_10_sources/eval_pure_10src.py) | per-source, per-cell evaluation at N=100 (asserts 436 samples) |

```bash
python "03_main_experiments/Li-ion_10_sources/train_dual_10src.py"
python "03_main_experiments/Li-ion_10_sources/train_pure_10src.py"
python "03_main_experiments/Li-ion_10_sources/eval_dual_10src.py"
python "03_main_experiments/Li-ion_10_sources/eval_pure_10src.py"
```

> MIX_large training at `et=100` is memory-hungry; the scripts assume the full set of cells fits in RAM on the original machine.

## Ablations (paper Sec. 5)

CALB / Na-ion / Zn-ion fusion-path chains (EmbedAdd / LateFusion / DualFusion variants):

```bash
sh "04_ablation_studies/run_ablation_calb.sh"
sh "04_ablation_studies/run_ablation_naion.sh"
sh "04_ablation_studies/run_ablation_zn.sh"
sh "04_ablation_studies/run_ablation_eval.sh"
```

Li-ion 10-source ablations:

| Script | Purpose |
|--------|---------|
| [`train_feat_noISU.py`](04_ablation_studies/Li-ion_10_sources/train_feat_noISU.py) | feature ablation: A / B / C / ABC |
| [`train_path_noISU.py`](04_ablation_studies/Li-ion_10_sources/train_path_noISU.py) | fusion-path ablation: EmbedAdd / LateFusion / DualFusion |
| [`eval_ablation_noISU.py`](04_ablation_studies/Li-ion_10_sources/eval_ablation_noISU.py) | ablation evaluation |

## Pretrained checkpoints

The final weights (8 checkpoints, ~108 MB: four Dual backbones × Li-ion 10-source protocol, plus the `et=100` variants) are distributed separately from the code — via GitHub Releases or Zenodo — and are expected at `checkpoints_11_17_no2src/` by the eval scripts. Contact the authors if you need them before the release is published.

## License

- **Code**: MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Zihao Xu. The code builds on [BatteryLife](https://github.com/Ruifeng-Tan/BatteryLife) (MIT, © 2025 Ruifeng Tan); keep its LICENSE file when you vendor that repository.
- **Derived data** (physics feature cache and any data files we generated): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — see [LICENSE-DATA](LICENSE-DATA).
- **Raw third-party datasets**: remain under their original terms as distributed by BatteryLife and the original sources; we do not relicense them.

## Citation

```bibtex
@inproceedings{tan2025batterylife,
  title   = {BatteryLife: A Comprehensive Dataset and Benchmark for Battery Life Prediction},
  author  = {Tan, Ruifeng and Hong, Weixiang and Tang, Jiayue and others},
  booktitle = {Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '25)},
  year    = {2025}
}
```

```bibtex
% TODO: add the DualFusion citation once the paper is published.
@article{dualfusion,
  title   = {DualFusion: Degradation-Informed Dual-Level Fusion for Early Battery Cycle-Life Prediction},
  author  = {Xu, Zihao and others},
  note    = {in submission}
}
```

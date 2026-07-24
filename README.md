# Toronto-3D Point-Cloud Semantic Segmentation

An end-to-end pipeline for **semantic segmentation of the [Toronto-3D](https://github.com/WeikaiTan/Toronto-3D) MLS point cloud** into 8 classes, built around a custom EdgeConv + attention segmenter.

**Classes (post-remap):** `0 Road · 1 Road marking · 2 Natural · 3 Building · 4 Utility line · 5 Pole · 6 Car · 7 Fence` (raw *Unclassified* is mapped to an ignore label).

## Pipeline

The workflow is a set of numbered stage scripts (driven by a single YAML config):

| Stage | Script | Purpose |
|-------|--------|---------|
| 1 | `01_downsample.py` | Parallel Poisson-disk downsampling of raw `.las/.laz` via PDAL. |
| 2–3 | `02_extract_features.py` | Compute the 17-D per-point feature descriptor (normals, PCA geometry, height, RGB), slice into overlapping super-chunks, cache as `.npz`. |
| 3 | `03_train.py` | Train the segmenter (single train/val tower split; MLflow logging; multiple checkpoint selectors). |
| 4 | `04_infer.py` | Full-resolution inference on raw towers with test-time augmentation; writes labelled `.las`. |
| — | `run_pipeline.py` | Convenience driver that chains the stages. |

## Package layout

```
pointcloud_seg/
├── preprocessing/     # downsample, feature extraction, chunking, augmentation, merge, projection
├── model/             # EdgeConv, attention, pooling, norm, segmenter
├── train/             # dataset, loss (weighted CE / focal + Lovász), trainer
├── sample_configs/    # config.yaml — all hyperparameters & paths
├── legacy_pointnet/   # earlier PointNet-based experiments
└── data/              # (untracked) raw / downsampled / cache / outputs
```

## Setup

```bash
pip install -r pointcloud_seg/requirements.txt
```

**System prerequisite (not pip-installable):** PDAL ≥ 2.6 for downsampling —
`conda install -c conda-forge pdal`.

**GPU:** `requirements.txt` pins the CPU torch wheel; install the matching CUDA build
from https://pytorch.org/get-started/locally/ (tested on torch 2.8.0 + cu128).

## Usage

```bash
# 1. downsample raw clouds
python 01_downsample.py --config pointcloud_seg/sample_configs/config.yaml

# 2. extract features + build chunk cache
python 02_extract_features.py --config pointcloud_seg/sample_configs/config.yaml

# 3. train (place towers into train/ and val/ folders)
python 03_train.py --config pointcloud_seg/sample_configs/config.yaml \
    --from-cache --train-dir <train_dir> --val-dir <val_dir> --save-dir <out_dir>

# 4. infer on a raw tower
python 04_infer.py --config pointcloud_seg/sample_configs/config.yaml --files <tower>.las
```

See `pointcloud_seg/sample_configs/config.yaml` for the full set of tunable
hyperparameters (model widths, augmentation, loss, TTA, checkpoint selection).

## Notes

- Trained checkpoints and all generated data (`pointcloud_seg/data/`) are **not tracked**
  in this repository — see `.gitignore`.

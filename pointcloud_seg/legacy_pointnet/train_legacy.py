"""
Train the LEGACY PointNet/DGCNN model on the CURRENT pipeline.

This is a near-copy of the project's 03_train.py. The only difference is the monkey-patch
below: it replaces the model class that `train_single_fold` instantiates with the legacy
adapter, so the entire existing pipeline (dataset, augmentation, loss, AMP, MLflow logging,
checkpoint selection) runs unchanged against the old architecture. No existing file is edited.

Example:
    python pointcloud_seg/legacy_pointnet/train_legacy.py \
        --config pointcloud_seg/sample_configs/config.yaml \
        --train-dir data/split/train \
        --val-dir   data/split/val \
        --save-dir  outputs/legacy_run_01

From cache:
    python pointcloud_seg/legacy_pointnet/train_legacy.py \
        --config my_config.yaml --from-cache \
        --train-dir data/cache/train --val-dir data/cache/val \
        --save-dir outputs/legacy_run_cached
"""

import argparse
import os
import sys
from pathlib import Path

import torch

# Put the project root (parent of the pointcloud_seg package) on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pointcloud_seg.config import Config
from pointcloud_seg.train.dataset import list_towers_in_dir

# --- Non-invasive model swap ---------------------------------------------------------
# train_single_fold builds the model via the bare global name `CellTowerSegmenter` in the
# trainer module, resolved at call time. Rebinding that global swaps in the legacy model
# without touching trainer.py.
import pointcloud_seg.train.trainer as trainer_mod
from pointcloud_seg.train.trainer import train_single_fold
from pointcloud_seg.legacy_pointnet.adapter import LegacyPointNetSegmenter
from pointcloud_seg.legacy_pointnet.lazy_trainer import LazyDeviceTrainer

trainer_mod.CellTowerSegmenter = LegacyPointNetSegmenter
# train_single_fold builds the trainer via the bare global `Trainer` (same late-binding as
# above), so rebinding it swaps in lazy per-chunk GPU loading: the padded batch stays on the
# host and only each chunk is copied to the device when processed, so peak input memory is
# ~one chunk regardless of batch_size.
trainer_mod.Trainer = LazyDeviceTrainer
# -------------------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Train the legacy PointNet/DGCNN model (single fold) on the current pipeline"
    )
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    parser.add_argument("--save-dir", required=True, help="Where to write checkpoints + logs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    # folder-based split
    parser.add_argument("--train-dir", required=True,
                        help="Folder of training towers (.las/.laz, or cache tower dirs with --from-cache)")
    parser.add_argument("--val-dir", required=True,
                        help="Folder of validation towers (any number; metrics pooled)")

    # cache mode
    parser.add_argument("--from-cache", action="store_true",
                        help="Folders are cache roots of per-tower chunk_*.npz dirs")

    # overrides
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--amp", action="store_true", default=None)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)

    # apply overrides
    if args.lr is not None:
        cfg.lr = args.lr
    if args.epochs is not None:
        cfg.max_epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.amp is not None:
        cfg.amp = args.amp

    # resolve towers from the two folders (per intake mode)
    train_paths = list_towers_in_dir(args.train_dir, from_cache=args.from_cache)
    val_paths = list_towers_in_dir(args.val_dir, from_cache=args.from_cache)

    os.makedirs(args.save_dir, exist_ok=True)
    cfg.checkpoint_dir = args.save_dir
    cfg.to_yaml(os.path.join(args.save_dir, "config_used.yaml"))

    from pointcloud_seg.legacy_pointnet.adapter import ATTENTION_TYPE, FEATURE_TRANSFORM
    print(f"*** LEGACY MODEL: {LegacyPointNetSegmenter.__name__} "
          f"(attention={ATTENTION_TYPE}, feature_transform={FEATURE_TRANSFORM}) ***")
    print(f"Config saved → {args.save_dir}/config_used.yaml")
    print(f"MLflow URI    : {cfg.log_dir}")
    print(f"Experiment    : {cfg.mlflow_experiment}")
    print(f"Train towers  : {len(train_paths)} from {args.train_dir}")
    print(f"Val towers    : {[Path(p).stem for p in val_paths]} from {args.val_dir}")

    train_single_fold(
        config=cfg,
        train_paths=train_paths,
        val_paths=val_paths,
        save_dir=args.save_dir,
        device=args.device,
        from_cache=args.from_cache,
        cache_dir=cfg.cache_dir,
    )


if __name__ == "__main__":
    main()

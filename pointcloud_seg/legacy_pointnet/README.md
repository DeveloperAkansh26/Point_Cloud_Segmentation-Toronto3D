# legacy_pointnet — run the old PointNet/DGCNN model on the current pipeline

This folder lets you train and evaluate the **previous** segmentation model
(`PointCloudSemanticSegmenter`: PointNet + DGCNN-EdgeConv + STN + self/spectral attention)
through the **current** `pointcloud_seg` pipeline — same dataset, augmentation, loss, AMP,
MLflow logging, and checkpointing — **without modifying any existing pipeline code**.

It is purely additive. Nothing under `model/`, `train/`, `config.py`, `infer.py`, or the
`0X_*.py` scripts is touched.

## Files

| File | Purpose |
|------|---------|
| `architecture.py` | Faithful copy of the old model's network code (from `model.py`). The old `PointCloudLaz` dataset and `calculate_class_weights` are intentionally omitted — the pipeline provides its own. |
| `adapter.py` | `LegacyPointNetSegmenter` — wraps the old model to match the `CellTowerSegmenter` interface the pipeline expects. Holds the legacy-only knobs. |
| `train_legacy.py` | Training entrypoint. Mirrors `03_train.py`, plus monkey-patches that swap in both the legacy model and `LazyDeviceTrainer`. |
| `lazy_trainer.py` | `LazyDeviceTrainer` — a `Trainer` subclass that copies each chunk to the GPU only when processed (see "GPU memory" below). |
| `infer_legacy.py` | Inference entrypoint. Mirrors `04_infer.py`, plus the same patch against `pointcloud_seg.infer`. |

## How the swap works (no edits to the pipeline)

`train_single_fold` builds the model via the bare global name `CellTowerSegmenter` in
`pointcloud_seg/train/trainer.py`, resolved at call time. `train_legacy.py` simply rebinds
that global to `LegacyPointNetSegmenter` before training:

```python
import pointcloud_seg.train.trainer as trainer_mod
trainer_mod.CellTowerSegmenter = LegacyPointNetSegmenter
```

`train_legacy.py` rebinds the trainer class the same way, so training uses lazy GPU loading:

```python
trainer_mod.Trainer = LazyDeviceTrainer
```

`infer_legacy.py` does the same against `pointcloud_seg.infer`.

## GPU memory: lazy per-chunk loading

The stock `Trainer.train_epoch` moves the whole padded batch `(B, M_max, 17)` to the GPU up
front, then slices per chunk. Since chunks are already processed sequentially with a per-chunk
`backward()`, that only kept all `B` chunks' inputs resident at once. `LazyDeviceTrainer`
(in `lazy_trainer.py`) overrides `train_epoch` to keep the batch on the host and copy only the
unpadded slice `feats[i, mask_i]` to the device inside the loop. Effect: peak GPU *input* memory
is ~one chunk regardless of `batch_size`. (`Trainer.validate` already loaded per-chunk, so only
training changed.) The dominant cost of this O(N²) model — a single chunk's KNN/attention
forward — is unchanged; to fit larger towers, reduce points-per-chunk.

## The interface bridge

| Pipeline expects | Old model gives | Adapter does |
|---|---|---|
| `Model(config)` | `PointCloudSemanticSegmenter(k, num_features, feature_transform, attention_type)` | builds it with `k=num_classes`, `num_features=17` |
| `forward(feats:(N,17), xyz:(N,3)) → (N,K)` | `forward((B,D,N)) → (logits(B,N,K), trans, trans_feat)` | adds batch dim + transposes in, squeezes batch out, discards `trans`/`trans_feat` |
| `.num_features`, `.num_classes` | — | exposed as properties |
| batch size 1 per chunk | T-Net `BatchNorm1d` crashes at batch 1 | `_B1SafeBatchNorm1d` falls back to running stats for the 2D global vectors only |

The 17-D feature order (xyz, height, normals, PCA, RGB) matches the old model's internal split
(`xyz[:3]`, `height[3:4]`, `normals[4:7]`, `shape_feats[7:]`), so `num_features=17` is valid.

## Run

Training (uses your existing config and train/val split, unchanged):

```bash
python pointcloud_seg/legacy_pointnet/train_legacy.py \
    --config pointcloud_seg/sample_configs/config.yaml \
    --train-dir <train_dir> \
    --val-dir   <val_dir> \
    --save-dir  outputs/legacy_run_01
    # optional: --from-cache  --epochs N  --batch-size N  --lr X  --no-amp
```

Inference with a checkpoint produced above:

```bash
python pointcloud_seg/legacy_pointnet/infer_legacy.py \
    --config pointcloud_seg/sample_configs/config.yaml \
    --checkpoint outputs/legacy_run_01/best_model.pt \
    --raw data/raw/tower.las --output results/tower_labelled.las
```

## Experiment knobs

Edit the constants at the top of `adapter.py` (they can't live in the YAML — `Config.from_yaml`
drops keys the `Config` dataclass doesn't define):

```python
ATTENTION_TYPE    = "self"   # "self" | "spectral" | "none"
FEATURE_TRANSFORM = True     # 64x64 feature-space STN
```

## Known caveats

- **O(N²) memory/time.** The old model builds N×N matrices per chunk (`dilated_knn` via
  `torch.cdist`; `SelfAttention`/`SpectralAttention` over N points). Current chunks can be much
  larger than what the old per-chunk pipeline used. If you hit OOM or it's slow, reduce the
  points-per-chunk / `batch_size` in the config for these experiments.
- **STN regularizer dropped.** `feature_transform_regularizer(trans_feat)` is not applied — the
  pipeline loss doesn't accept an auxiliary term. The STN still runs, just unconstrained.
- **Batch-1 T-Net BatchNorm** uses running stats (see `_B1SafeBatchNorm1d`) rather than batch
  stats, because the trainer feeds one chunk at a time. This only affects the auxiliary T-Net
  global vectors, not the main (B, C, N) feature-map BatchNorms.
- **Checkpoint compatibility.** Checkpoints from `train_legacy.py` hold the legacy `state_dict`
  and load only via `infer_legacy.py`, not the stock `04_infer.py`.

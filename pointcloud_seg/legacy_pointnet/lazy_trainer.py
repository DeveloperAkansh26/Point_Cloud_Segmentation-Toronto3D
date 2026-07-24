"""
Trainer variant that moves each chunk to the GPU only when it is processed.

`LazyDeviceTrainer` is a drop-in subclass of the pipeline's `Trainer`. It overrides only
`train_epoch`: instead of copying the whole padded batch `(B, M_max, 17)` to the device up
front, it keeps the batch on the host and copies just the unpadded per-chunk slice
`feats[i, mask_i]` to the device inside the per-chunk loop.

Why this is safe / why it helps:
- The base `train_epoch` already processes one chunk at a time and calls `backward()` per
  chunk, so forward activations never accumulate across the batch. The only thing the
  whole-batch transfer did was keep all B chunks' inputs resident on the GPU at once.
- After this change, peak GPU *input* memory is ~one chunk regardless of `batch_size`.
- `Trainer.validate` already loads each chunk to the device individually, so only training
  needed the change.
- The dominant cost of the legacy O(N^2) model is a single chunk's KNN/attention forward;
  that is unchanged here.

This file is additive — it is wired in by train_legacy.py via a runtime monkey-patch and does
not touch any existing pipeline code. The body of `train_epoch` is a faithful copy of
`pointcloud_seg/train/trainer.py:Trainer.train_epoch`, differing only in the device-placement
lines. Module-level helpers are referenced through the trainer module namespace (`T.<name>`) so
they stay in sync with the originals.
"""

from typing import Dict, List, Optional

import pointcloud_seg.train.trainer as T
from pointcloud_seg.train.trainer import Trainer


class LazyDeviceTrainer(Trainer):
    """`Trainer` that copies each chunk to the GPU lazily (see module docstring)."""

    def train_epoch(self, epoch: Optional[int] = None) -> Dict:
        # Re-roll the per-epoch background-chunk skip set (reproducible: seed + epoch).
        if self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch if epoch is not None else 0)

        self.model.train()
        total_ce = 0.0
        total_lovasz = 0.0
        all_preds: List = []
        all_labels: List = []

        self.optimizer.zero_grad(set_to_none=True)
        accum = self.config.grad_accum_steps
        w = self.criterion.class_weights.to(self.device) if self.criterion.class_weights is not None else None

        desc = f"Epoch {epoch} [train]" if epoch is not None else "train"
        pbar = T.tqdm(self.train_loader, desc=desc, leave=False, unit="batch")
        running_loss = 0.0
        for step, (feats, labels, mask) in enumerate(pbar):
            # feats: (B, M, 17), labels: (B, M), mask: (B, M) — kept on the HOST.
            # Only the unpadded per-chunk slice is copied to the device below, so peak
            # GPU input memory is ~one chunk instead of the whole batch.

            B = feats.shape[0]
            step_ce = 0.0
            step_lovasz = 0.0
            valid_chunks = 0

            # Process each chunk independently so KNN is built per-chunk, not across
            # the whole batch. Each chunk uses its own local (XY-centred) coordinate
            # system, so mixing them in one flat tensor would give physically
            # meaningless neighbours. This matches inference, which also runs one
            # chunk at a time.
            for i in range(B):
                mask_i = mask[i]                                              # (M,) bool, host
                feats_i = feats[i, mask_i].to(self.device, non_blocking=True)   # (M_actual, 17) → GPU
                labels_i = labels[i, mask_i].to(self.device, non_blocking=True)  # (M_actual,)   → GPU

                if feats_i.shape[0] == 0:
                    continue

                xyz_i = feats_i[:, :3]

                with T.autocast(enabled=self.config.amp):
                    logits_i = self.model(feats_i, xyz_i)           # (M_actual, K)
                    ce = T.classification_term(
                        logits_i, labels_i, weight=w,
                        loss_type=self.config.loss_type,
                        focal_gamma=self.config.focal_gamma,
                    )
                    ll = T.lovász_softmax(logits_i, labels_i)
                    # Divide by B*accum: average over chunks in the batch and
                    # over gradient-accumulation steps so the effective scale
                    # matches the original single-forward-pass formulation.
                    loss_i = (self.config.loss_ce_weight * ce + self.config.loss_lovasz_weight * ll) / (B * accum)

                self.scaler.scale(loss_i).backward()
                step_ce += ce.item()
                step_lovasz += ll.item()
                valid_chunks += 1

                all_preds.append(logits_i.argmax(dim=-1).detach().cpu().numpy())
                all_labels.append(labels_i.cpu().numpy())

            if valid_chunks > 0:
                step_ce_avg = step_ce / valid_chunks
                step_lovasz_avg = step_lovasz / valid_chunks
                total_ce += step_ce_avg
                total_lovasz += step_lovasz_avg
                running_loss = (
                    self.config.loss_ce_weight * step_ce_avg
                    + self.config.loss_lovasz_weight * step_lovasz_avg
                )
                pbar.set_postfix(loss=f"{running_loss:.4f}")

            if (step + 1) % accum == 0:
                self.scaler.unscale_(self.optimizer)
                T.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

        # final accum flush
        if len(self.train_loader) % accum != 0:
            self.scaler.unscale_(self.optimizer)
            T.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)

        n = max(len(self.train_loader), 1)
        metrics = T.compute_iou(T.np.concatenate(all_preds), T.np.concatenate(all_labels), self.config.num_classes)
        metrics["ce_loss"] = total_ce / n
        metrics["lovasz_loss"] = total_lovasz / n
        metrics["loss"] = (self.config.loss_ce_weight * total_ce + self.config.loss_lovasz_weight * total_lovasz) / n
        return metrics

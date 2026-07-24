"""
Adapter that makes the legacy PointNet/DGCNN model
(`architecture.PointCloudSemanticSegmenter`) look exactly like the current pipeline's
`CellTowerSegmenter`, so it can be trained/evaluated through the existing trainer, loss,
dataset and checkpoint machinery without changing any of that code.

Pipeline contract reproduced here (see pointcloud_seg/model/segmenter.py):
    model = Model(config)
    logits = model(feats: (N, 17), xyz: (N, 3))   # single tensor, unbatched
    model.num_features / model.num_classes         # read at checkpoint time

The trainer runs ONE chunk at a time (train/trainer.py:319), so this adapter always sees a
single sample. The legacy T-Net heads apply BatchNorm1d to globally-pooled (1, C) vectors,
which raises "Expected more than 1 value per channel when training" at batch size 1. The
original model.py avoided this only because its old DataLoader batched several samples.
`_B1SafeBatchNorm1d` fixes that for the 2D global-vector case (falls back to running stats)
while leaving the (B, C, N) feature-map BatchNorms — the ones that actually matter — untouched.
"""

import torch
import torch.nn as nn

from pointcloud_seg.legacy_pointnet.architecture import PointCloudSemanticSegmenter

# --- Experiment knobs ----------------------------------------------------------------
# Config.from_yaml only keeps keys already on the Config dataclass, so unknown YAML keys
# are silently dropped. These legacy-only switches therefore live here — edit and re-run to
# try variants (e.g. ATTENTION_TYPE = "spectral" or "none", FEATURE_TRANSFORM = False).
ATTENTION_TYPE = "self"      # "self" | "spectral" | "none"  (old default: "self")
FEATURE_TRANSFORM = True     # enable the 64x64 feature-space STN (old default: True)
# -------------------------------------------------------------------------------------


class _B1SafeBatchNorm1d(nn.BatchNorm1d):
    """BatchNorm1d that tolerates a batch of 1.

    Identical to nn.BatchNorm1d for the (B, C, N) feature maps. Only when it receives a 2D
    (B, C) tensor with B < 2 while training — the globally-pooled T-Net vectors — does it
    diverge: batch statistics are undefined for one sample, so it normalizes with the
    running stats instead of crashing.
    """

    def forward(self, x):
        if self.training and x.dim() == 2 and x.shape[0] < 2:
            was_training = self.training
            self.eval()
            try:
                return super().forward(x)
            finally:
                self.train(was_training)
        return super().forward(x)


def _make_batchnorm_b1_safe(module: nn.Module) -> None:
    """In-place: retype every plain nn.BatchNorm1d to the batch-1-safe variant.

    Reassigning __class__ is safe because the subclass adds no instance state and shares
    nn.BatchNorm1d's __init__ — it only overrides forward().
    """
    for m in module.modules():
        if type(m) is nn.BatchNorm1d:
            m.__class__ = _B1SafeBatchNorm1d


class LegacyPointNetSegmenter(nn.Module):
    """Pipeline-compatible wrapper around the legacy PointCloudSemanticSegmenter."""

    def __init__(self, config):
        super().__init__()
        self._num_features = config.num_features      # 17 (pipeline feature builder)
        self._num_classes = config.num_classes        # e.g. 5

        self.net = PointCloudSemanticSegmenter(
            k=config.num_classes,
            num_features=config.num_features,
            feature_transform=FEATURE_TRANSFORM,
            attention_type=ATTENTION_TYPE,
        )
        _make_batchnorm_b1_safe(self.net)

    @property
    def num_features(self) -> int:
        return self._num_features

    @property
    def num_classes(self) -> int:
        return self._num_classes

    def forward(self, feats: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
        """feats: (N, 17), xyz: (N, 3) -> logits: (N, num_classes).

        xyz is accepted to match the pipeline signature but unused: the legacy net derives
        its xyz from feats[:, :3] (the pipeline's xyz_local), preserving original behaviour.
        The auxiliary STN matrices (trans, trans_feat) are discarded — the pipeline loss does
        not consume a feature-transform regularizer.
        """
        x = feats.transpose(0, 1).unsqueeze(0).contiguous()   # (1, 17, N)
        logits, _trans, _trans_feat = self.net(x)             # logits: (1, N, k)
        return logits.squeeze(0)                              # (N, num_classes)

"""
Legacy PointNet + DGCNN-EdgeConv + STN segmentation architecture.

This is a faithful, verbatim copy of the *network* code from the user's previous
`model.py` (the `PointCloudSemanticSegmenter` model and its building blocks). It is kept
here, isolated from the current pipeline's `model/` package, purely for experiments.

NOTE: the original `model.py` also contained a `PointCloudLaz` dataset and a
`calculate_class_weights` helper. Those are intentionally NOT copied here — the current
pipeline supplies its own dataset (`pointcloud_seg/train/dataset.py`) and class-weight
computation (`pointcloud_seg/train/loss.compute_class_weights`). Only the model graph is
reproduced so the old architecture trains under the existing pipeline.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralAttention(nn.Module):
    def __init__(self, channels, k_eigenvectors=32, eps=1e-4):
        super().__init__()
        self.k = k_eigenvectors
        self.eps = eps
        self.proj = nn.Conv1d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.eigen_weights = nn.Parameter(torch.ones(k_eigenvectors))

    def forward(self, x):
        B, C, N = x.shape

        # --- safe ??? ---
        if N < 8 or C < 2:
            return x

        k = min(self.k, N, C)
        x_proj = self.proj(x)
        x_centered = x_proj - x_proj.mean(dim=2, keepdim=True)

        cov = torch.bmm(x_centered.transpose(1, 2), x_centered) / max(C - 1, 1)

        # --- baad ka fix ---
        I = torch.eye(N, device=x.device).unsqueeze(0)
        cov = cov + self.eps * I

        # --- baad ka skip---
        try:
            eigenvalues, eigenvectors = torch.linalg.eigh(cov)
        except RuntimeError:
            return x  # skip attention

        top_eigenvectors = eigenvectors[:, :, -k:]
        top_eigenvalues = eigenvalues[:, -k:]

        eigen_attn = F.softmax(top_eigenvalues, dim=-1)
        eigen_attn = eigen_attn * F.softmax(self.eigen_weights[:k], dim=0)

        x_spectral = torch.bmm(x_proj, top_eigenvectors)
        x_spectral = x_spectral * eigen_attn.unsqueeze(1)
        out = torch.bmm(x_spectral, top_eigenvectors.transpose(1, 2))

        return self.gamma * out + x


def knn(x, k):
    # x: (B, C, N) -> needs to be (B, N, C) for cdist
    x_transposed = x.transpose(2, 1)

    # torch.cdist is heavily optimized on CUDA
    pairwise_distance = torch.cdist(x_transposed, x_transposed, p=2.0)

    # We want the smallest distances, so we don't need to negate.
    # largest=False gives us the nearest neighbors.
    idx = pairwise_distance.topk(k=k, dim=-1, largest=False)[1]
    return idx


def dilated_knn(x, k, dilation=2):
    """
    Finds k*dilation neighbors and returns every 'dilation'-th neighbor.
    """
    # Grab more neighbors than we need
    total_k = k * dilation

    x_transposed = x.transpose(2, 1)
    pairwise_distance = torch.cdist(x_transposed, x_transposed, p=2.0)

    # Get indices of the larger pool
    idx = pairwise_distance.topk(k=total_k, dim=-1, largest=False)[1]  # (B, N, total_k)

    # Slice to get every 4th neighbor: [:, :, 0, 4, 8, 12...]
    dilated_idx = idx[:, :, ::dilation]

    return dilated_idx


def get_graph_feature(x, k=20, idx=None):
    x = x.float()
    B, C, N = x.size()
    if idx is None:
        idx = knn(x, k=k)

    device = x.device
    idx_base = torch.arange(0, B, device=device).view(-1, 1, 1) * N
    idx = idx + idx_base
    idx = idx.view(-1)

    x = x.transpose(2, 1).contiguous()  # (B, N, C)
    feature = x.view(B * N, C)[idx, :]
    feature = feature.view(B, N, k, C)

    # Use expand instead of repeat to save VRAM and time!
    x_expanded = x.unsqueeze(2).expand(B, N, k, C)

    feature = torch.cat((feature - x_expanded, x_expanded), dim=3)
    return feature.permute(0, 3, 1, 2).contiguous()  # (B, 2C, N, k)


class EdgeConv(nn.Module):
    def __init__(self, in_channels, out_channels, k=20, use_relu=True, layer_id=1, dilation=4):
        super().__init__()
        self.k = k
        self.use_relu = use_relu
        self.layer_id = layer_id
        self.dilation = dilation
        layers = [
            nn.Conv2d(2 * in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        if use_relu:
            layers.append(nn.LeakyReLU(negative_slope=0.2))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x, xyz, precomputed_idx=None):
        if precomputed_idx is not None:
            idx = precomputed_idx
        elif self.layer_id <= 3:
            idx = dilated_knn(xyz, k=self.k, dilation=self.dilation)
        else:
            idx = dilated_knn(x, k=self.k, dilation=1)  # Dynamic graph feature space

        neighbors = get_graph_feature(x, k=self.k, idx=idx)  # (B, 2C, N, k)
        out = self.mlp(neighbors)          # (B, out_channels, N, k)
        out = out.max(dim=-1)[0]          # (B, out_channels, N)
        return out


class SelfAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.query = nn.Conv1d(channels, channels // 4, 1)
        self.key   = nn.Conv1d(channels, channels // 4, 1)
        self.value = nn.Conv1d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, N = x.shape

        # Keep projections in AMP (fast)
        q = self.query(x).permute(0, 2, 1)  # B, N, C//4
        k = self.key(x)                    # B, C//4, N
        v = self.value(x)                  # B, C, N

        # --- FORCE ATTENTION MATRIX TO FLOAT32 ---
        # This prevents the BMM from overflowing 65,504
        with torch.cuda.amp.autocast(enabled=False):
            q, k = q.float(), k.float()
            # Calculate similarity matrix
            attn = torch.bmm(q, k) / ((C // 4) ** 0.5)
            # Softmax in float32 is much more stable
            attn = F.softmax(attn, dim=-1)
        # ------------------------------------------

        # Convert back to half (if needed) to multiply with 'v'
        # Autocast will handle the precision of this BMM automatically
        out = torch.bmm(v, attn.permute(0, 2, 1).to(v.dtype))

        return self.gamma * out + x


class PointTransformer(nn.Module):
    def __init__(self, num_features=9):
        super().__init__()
        self.conv1 = nn.Conv1d(num_features, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)

        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 9)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        x = torch.max(x, 2)[0]
        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))

        return self.fc3(x).view(-1, 3, 3)


class ConvTNet(nn.Module):
    def __init__(self, k=64):
        super().__init__()
        self.k = k
        self.conv1 = nn.Conv1d(k, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)

        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        x = torch.max(x, 2)[0]
        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))

        return self.fc3(x).view(-1, self.k, self.k)


class PointNetfeature(nn.Module):
    def __init__(self, num_features=9, global_feat=False, feature_transform=True, attention_type="self"):
        super().__init__()

        self.stn = PointTransformer(num_features)

        # 1. Stacked EdgeConvs with increasing k for a wider receptive field
        self.k1 = 24
        self.k2 = 24
        self.k3 = 64
        self.k4 = 32
        self.edgeconv1 = EdgeConv(num_features, 64, k=self.k1, layer_id=1)
        self.edgeconv2 = EdgeConv(64, 64, k=self.k2, layer_id=2)
        self.edgeconv3 = EdgeConv(64, 128, k=self.k3, layer_id=3)
        self.edgeconv4 = EdgeConv(128, 256, k=self.k4, layer_id=4)  # Feature space

        # 2. Feature Fusion Layer (concatenates all local features)
        # 64 + 64 + 128 + 256 = 512
        self.conv_fuse = nn.Sequential(
            nn.Conv1d(512, 1024, kernel_size=1, bias=False),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(negative_slope=0.2)
        )

        self.global_feat = global_feat
        self.feature_transform = feature_transform

        if feature_transform:
            self.fstn = ConvTNet(64)

        if attention_type == "spectral":
            self.attention = SpectralAttention(1024)
        elif attention_type == "self":
            self.attention = SelfAttention(1024)
        else:
            self.attention = None

    def forward(self, x):
        B, D, N = x.shape

        x_orig = x.transpose(2, 1)  # (B, N, 10)
        xyz = x_orig[:, :, :3].float()
        height = x_orig[:, :, 3:4].float()
        normals = x_orig[:, :, 4:7].float()
        shape_feats = x_orig[:, :, 7:].float()

        # 1. Calculate transformation matrix
        with torch.cuda.amp.autocast(enabled=False):
            trans = self.stn(x.float())

        # 2. Apply transformation to BOTH points AND normals
        xyz = torch.bmm(xyz, trans)
        normals = torch.bmm(normals, trans)  # CRITICAL FIX

        # 3. Recombine in the exact same order
        x = torch.cat([xyz, height, normals, shape_feats], dim=2)
        x = x.transpose(2, 1).contiguous()  # Back to (B, D, N)

        xyz_for_knn = xyz.transpose(2, 1).contiguous()  # (B, 3, N)
        # if torch.isnan(xyz_for_knn).any(): print("NaN in xyz_for_knn output")

        base_idx = dilated_knn(xyz_for_knn, k=max(self.k1, self.k2, self.k3, self.k4), dilation=3)
        # if torch.isnan(base_idx_32).any(): print("NaN in base_idx_32 output")

        x1 = self.edgeconv1(x, xyz_for_knn, precomputed_idx=base_idx[:, :, :self.k1])

        if self.feature_transform:
            trans_feat = self.fstn(x1)
            x1 = torch.bmm(x1.transpose(2, 1).float(), trans_feat.float()).transpose(2, 1)
        else:
            trans_feat = None

        # if torch.isnan(x1).any(): print("NaN in x1 output")

        x2 = self.edgeconv2(x1, xyz_for_knn, precomputed_idx=base_idx[:, :, :self.k2])
        x3 = self.edgeconv3(x2, xyz_for_knn, precomputed_idx=base_idx[:, :, :self.k3])
        x4 = self.edgeconv4(x3, xyz_for_knn, precomputed_idx=None)  # knn using feature map

        pointfeat = torch.cat((x1, x2, x3, x4), dim=1)  # (B, 512, N)
        x = self.conv_fuse(pointfeat)  # (B, 1024, N)

        if self.attention:
            x = self.attention(x)
        # if torch.isnan(x).any(): print("NaN in attention output")

        x = torch.clamp(x, min=-65000, max=65000)

        x_global = torch.max(x, 2, keepdim=True)[0]  # (B, 1024, 1)
        x_global_flat = x_global.view(-1, 1024)
        # if torch.isnan(x_global).any(): print("NaN in x_global output")

        if self.global_feat:
            return x_global_flat, trans, trans_feat
        else:
            x_global_repeated = x_global.expand(-1, -1, N)  # use expand instead of repeat
            return torch.cat([x_global_repeated, pointfeat], 1), trans, trans_feat


class PointCloudSemanticSegmenter(nn.Module):
    def __init__(self, k=11, num_features=5, feature_transform=True, attention_type="self"):
        super().__init__()

        self.k = k
        self.feat = PointNetfeature(
            num_features=num_features,
            global_feat=False,
            feature_transform=feature_transform,
            attention_type=attention_type
        )

        # Input is now 1536 because 1024 (global) + 512 (fused local)
        self.conv1 = nn.Conv1d(1536, 512, 1)
        self.conv2 = nn.Conv1d(512, 256, 1)
        self.conv3 = nn.Conv1d(256, 128, 1)
        self.conv4 = nn.Conv1d(128, self.k, 1)

        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(128)

        self.dp1 = nn.Dropout(0.4)  # Crucial for preventing overfitting on sparse data
        self.dp2 = nn.Dropout(0.4)

    def forward(self, x):
        B, _, N = x.shape
        x, trans, trans_feat = self.feat(x)

        x = self.dp1(F.relu(self.bn1(self.conv1(x))))
        x = self.dp2(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.conv4(x)

        logits = x.transpose(2, 1).contiguous()  # B, N, k
        # x = F.log_softmax(logits.view(-1, logits.size(-1)), dim=-1)
        # x = x.view(B, N, -1)

        return logits, trans, trans_feat

    def initialize_weights(self):
        for m in self.modules():
            # Kaiming is essential for Conv layers followed by LeakyReLU
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

            # BatchNorm should start with weight 1 and bias 0
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def load_pretrained_except_last_layer(self, pretrained_path):
        """
        Loads pretrained weights. If the final layer (conv4) shapes match,
        it loads the whole model. If they don't, it skips conv4 and initializes it.
        """
        pretrained_dict = torch.load(pretrained_path)
        current_dict = self.state_dict()

        filtered_dict = {}
        skipped_layers = []

        for k, v in pretrained_dict.items():
            if k in current_dict and v.shape == current_dict[k].shape:
                filtered_dict[k] = v
            else:
                skipped_layers.append(k)

        # Update the current state dict
        current_dict.update(filtered_dict)
        self.load_state_dict(current_dict)

        # Logic: If conv4 was skipped, initialize it. If not, it's already loaded!
        is_conv4_skipped = any("conv4" in layer for layer in skipped_layers)

        if is_conv4_skipped:
            print(f"Shape mismatch detected in: {skipped_layers}. Initializing fresh head.")
            nn.init.kaiming_normal_(self.conv4.weight, mode='fan_out', nonlinearity='linear')
            if self.conv4.bias is not None:
                nn.init.constant_(self.conv4.bias, 0)
        else:
            print("All layers (including classification head) matched shapes. Loaded FULL model.")

        print(f"Successfully processed weights from {pretrained_path}")


def feature_transform_regularizer(trans):
    trans = trans.float()
    d = trans.size(1)
    I = torch.eye(d, device=trans.device)[None, :, :]
    return torch.mean(
        torch.norm(torch.bmm(trans, trans.transpose(2, 1)) - I, dim=(1, 2))
    )

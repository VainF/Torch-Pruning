"""Slicing a non-feature (spatial) dimension of a channel-last tensor must not remap channels.

Regression test for https://github.com/VainF/Torch-Pruning/issues/490: pruning a HF Swin
Transformer with ``prune_hf_swin.py`` at a ratio < 0.5 crashed in the patch-merging LayerNorm,
e.g. ``normalized_shape=[304], got input of size [1, 64, 224]``.

Swin patch merging views its ``[B, H*W, C]`` input to channel-last ``[B, H, W, C]`` and gathers
four spatial quadrants ``input[:, 0::2, 0::2, :]`` ... which are concatenated on the channel dim.
Those strided slices act on the spatial dims (1, 2), not on channels (the last dim). The slice
index mapping assumed a 4-D tensor is NCHW (channel == dim 1) and therefore treated the ``0::2``
height slice as a channel slice, halving the channel indices that reached the merging module. The
producer was then pruned by N channels while the merging LayerNorm/reduction were pruned by only
N/2, giving the shape mismatch. ``update_slice_index_mapping`` now verifies the sliced dim against
the channel count, so a spatial slice of a channel-last tensor remaps nothing.

The model below reproduces the exact structure (3-D channel-last boundary, NHWC view + strided
slices inside a black-box custom-pruner module) without depending on ``transformers``.
"""
import sys, os

sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

import torch
import torch.nn as nn
from typing import Sequence

import torch_pruning as tp


class PatchMerge(nn.Module):
    """A Swin-style patch merging layer, pruned as a black box by a customized pruner."""

    def __init__(self, dim: int, height: int, width: int):
        super().__init__()
        self.dim = dim
        self.height = height
        self.width = width
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x):                               # x: [B, H*W, C]
        b, _, c = x.shape
        x = x.view(b, self.height, self.width, c)       # [B, H, W, C] (channel-last)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)         # [B, H/2, W/2, 4C]
        x = x.view(b, -1, 4 * c)                        # [B, H/2*W/2, 4C]
        return self.reduction(self.norm(x))             # [B, H/2*W/2, 2C]


class PatchMergePruner(tp.BasePruningFunc):
    def prune_out_channels(self, layer: nn.Module, idxs: Sequence[int]) -> nn.Module:
        tp.prune_linear_out_channels(layer.reduction, idxs)
        return layer

    def prune_in_channels(self, layer: nn.Module, idxs: Sequence[int]) -> nn.Module:
        dim = layer.dim
        idxs_repeated = idxs + [i + dim for i in idxs] + [i + 2 * dim for i in idxs] + [i + 3 * dim for i in idxs]
        tp.prune_linear_in_channels(layer.reduction, idxs_repeated)
        tp.prune_layernorm_out_channels(layer.norm, idxs_repeated)
        return layer

    def get_out_channels(self, layer):
        return layer.reduction.out_features

    def get_in_channels(self, layer):
        return layer.dim


class PatchMergeNet(nn.Module):
    def __init__(self, dim=32, height=16, width=16, num_classes=10):
        super().__init__()
        self.embed = nn.Linear(8, dim)
        self.merge = PatchMerge(dim, height, width)
        self.head = nn.Linear(2 * dim, num_classes)

    def forward(self, x):                               # x: [B, H*W, 8]
        return self.head(self.merge(self.embed(x)).mean(dim=1))


def _prune(ratio):
    torch.manual_seed(0)
    model = PatchMergeNet(dim=32, height=16, width=16).eval()
    example_inputs = torch.randn(1, 16 * 16, 8)
    model(example_inputs)  # sanity forward
    pruner = tp.pruner.BasePruner(
        model,
        example_inputs,
        importance=tp.importance.GroupMagnitudeImportance(p=2),
        pruning_ratio=ratio,
        ignored_layers=[model.head],
        customized_pruners={PatchMerge: PatchMergePruner()},
        root_module_types=(nn.Linear, nn.LayerNorm, PatchMerge),
    )
    for group in pruner.step(interactive=True):
        group.prune()
    model(example_inputs)  # must not raise: the merging LayerNorm/reduction stay consistent
    return model


def test_nhwc_spatial_slice_does_not_remap_channels():
    # ratios < 0.5 crashed before the fix (#490); 0.5 happened to work. Check a range.
    for ratio in (0.2, 0.25, 0.5):
        model = _prune(ratio)
        kept = model.embed.out_features
        # The patch-merging norm/reduction cover the 4 concatenated spatial quadrants, so their
        # feature size must stay 4x the (pruned) channel count -- not 2x, as the halving bug gave.
        assert model.merge.norm.normalized_shape[0] == 4 * kept, (
            ratio, model.merge.norm.normalized_shape[0], kept)
        assert model.merge.reduction.in_features == 4 * kept, (
            ratio, model.merge.reduction.in_features, kept)


if __name__ == '__main__':
    test_nhwc_spatial_slice_does_not_remap_channels()
    print("ok")

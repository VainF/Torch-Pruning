"""Index mapping of slice ops: a slice remaps channel indices only when it slices the channel dim.

#490: pruning a HF Swin Transformer with ``prune_hf_swin.py`` at a ratio < 0.5 crashed in the
patch-merging LayerNorm, e.g. ``normalized_shape=[304], got input of size [1, 64, 224]``.
Swin patch merging views its ``[B, H*W, C]`` input to channel-last ``[B, H, W, C]`` and gathers
four spatial quadrants ``input[:, 0::2, 0::2, :]`` ..., concatenated on the channel dim. The
strided slices act on the spatial dims (1, 2), not on channels (the last dim), but the slice
index mapping assumed a 4-D tensor is NCHW (channel == dim 1) and treated the ``0::2`` height
slice as a channel slice. It halved the channel indices reaching the merging module, so the
producer lost N channels while the merging LayerNorm/reduction lost only N/2.

``update_slice_index_mapping`` now compares the size of the sliced dim with the channel count of
the tensor being sliced, inferred from its producer: a spatial slice of a channel-last tensor
remaps nothing, while a real channel slice of an NCHW tensor, e.g. ``x[:, k:]`` in ReXNet / DPN,
keeps its mapping and shifts the indices by ``k``. Inferring those channels must also handle a
split chunk that feeds several slices, as in FocalNet. Each case is tested below.
"""
import sys, os, copy

sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

import pytest
import torch
import torch.nn as nn
from typing import Sequence

import torch_pruning as tp
from torch_pruning.ops import OPTYPE
from torch_pruning.dependency import shape_infer


def _slice_saves_input_sizes():
    # The channel check reads the input shape that autograd saves for a slice
    # (``_saved_self_sym_sizes``, PyTorch >= 1.13). Older versions keep the legacy behaviour.
    x = torch.zeros(1, 4, 4, 4, requires_grad=True)
    return hasattr(x[:, 0::2].grad_fn, "_saved_self_sym_sizes")


def _idxs(idxs):
    return sorted(int(getattr(i, "idx", i)) for i in idxs)


# --------------------------------------------------------------------------------------------
# A spatial slice of a channel-last tensor must not remap channels (#490)
# --------------------------------------------------------------------------------------------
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


def _prune_patch_merge(ratio):
    torch.manual_seed(0)
    model = PatchMergeNet(dim=32, height=16, width=16).eval()
    example_inputs = torch.randn(1, 16 * 16, 8)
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


@pytest.mark.skipif(not _slice_saves_input_sizes(),
                    reason="needs the slice input shape saved by autograd (PyTorch >= 1.13)")
def test_nhwc_spatial_slice_does_not_remap_channels():
    # Before the fix, every ratio failed on this model (the issue saw ratio 0.5 survive on Swin).
    for ratio in (0.2, 0.25, 0.5):
        model = _prune_patch_merge(ratio)
        kept = model.embed.out_features
        assert kept < 32
        # The patch-merging norm/reduction cover the 4 concatenated spatial quadrants, so their
        # feature size must stay 4x the (pruned) channel count -- not 2x, as the halving bug gave.
        assert model.merge.norm.normalized_shape[0] == 4 * kept, (
            ratio, model.merge.norm.normalized_shape[0], kept)
        assert model.merge.reduction.in_features == 4 * kept, (
            ratio, model.merge.reduction.in_features, kept)


# --------------------------------------------------------------------------------------------
# A channel slice of an NCHW tensor must keep its index mapping
# --------------------------------------------------------------------------------------------
class OffsetChannelSlice(nn.Module):
    """``x[:, 8:]`` of an NCHW tensor, as in ReXNet / DPN: conv2 only sees conv1's channels 8..31."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(24, 16, 3, padding=1)
        self.fc = nn.Linear(16, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x[:, 8:]))
        return self.fc(x.mean((2, 3)))


def test_nchw_channel_slice_keeps_index_mapping():
    torch.manual_seed(0)
    model = OffsetChannelSlice().eval()
    x = torch.randn(2, 3, 12, 12)
    pruned = [10, 20]  # conv1 channels inside the slice x[:, 8:]

    # Reference: removing a channel must act exactly like zeroing it (relu(0) == 0, no BN).
    reference = copy.deepcopy(model)
    with torch.no_grad():
        reference.conv1.weight[pruned] = 0
        reference.conv1.bias[pruned] = 0
        expected = reference(x)

    DG = tp.DependencyGraph().build_dependency(model, example_inputs=x)
    group = DG.get_pruning_group(model.conv1, tp.prune_conv_out_channels, idxs=pruned)
    conv2_idxs = [_idxs(idxs) for dep, idxs in group
                  if dep.target.module is model.conv2 and DG.is_in_channel_pruning_fn(dep.handler)]
    # conv1 channels 10 and 20 are conv2 input channels 2 and 12: shifted by the slice start.
    assert conv2_idxs == [[2, 12]], conv2_idxs

    group.prune()
    assert model.conv1.out_channels == 30 and model.conv2.in_channels == 22
    with torch.no_grad():
        out = model(x)
    assert torch.allclose(out, expected, atol=1e-5), (out - expected).abs().max().item()


# --------------------------------------------------------------------------------------------
# The channels of a slice that reads one chunk of a split, when that chunk feeds several ops
# --------------------------------------------------------------------------------------------
class GatedSplit(nn.Module):
    """FocalNet-style modulation: split q / ctx / gates, then read each gate with gates[:, l:l + 1]."""

    def __init__(self, dim=16, levels=3):
        super().__init__()
        self.dim, self.levels = dim, levels
        self.f = nn.Conv2d(dim, 2 * dim + levels, 1)
        self.h = nn.Conv2d(dim, dim, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        q, ctx, gates = torch.split(self.f(x), (self.dim, self.dim, self.levels), 1)
        ctx_all = 0
        for l in range(self.levels):
            ctx_all = ctx_all + ctx * gates[:, l:l + 1]
        return self.proj(q * self.h(ctx_all))


def test_slice_of_a_split_chunk_read_by_several_ops():
    torch.manual_seed(0)
    model = GatedSplit().eval()
    x = torch.randn(1, 16, 8, 8)
    # The gates chunk feeds several slices, so the split has more outputs than chunks. Inferring a
    # slice's channels indexed split_sizes by the output position instead of the chunk, which gave
    # the size of another chunk or an IndexError (and broke building the graph of FocalNet).
    DG = tp.DependencyGraph().build_dependency(model, example_inputs=x)
    if not any(node.type == OPTYPE.SPLIT for node in DG.module2node.values()):
        pytest.skip("this PyTorch version records torch.split as separate slices")
    gate_slices = [node for node in DG.module2node.values()
                   if node.type == OPTYPE.SLICE and any(n.type == OPTYPE.SPLIT for n in node.inputs)]
    assert len(gate_slices) == model.levels
    for node in gate_slices:
        assert shape_infer.infer_out_channels_recursively(DG, node, [0]) == model.levels


if __name__ == '__main__':
    test_nhwc_spatial_slice_does_not_remap_channels()
    test_nchw_channel_slice_keeps_index_mapping()
    test_slice_of_a_split_chunk_read_by_several_ops()
    print("ok")

"""Regression for invalid channel mappings during dependency traversal (#544)."""

import pytest
import torch
from torch import nn

import torch_pruning as tp
from torch_pruning.dependency.group import Group


class FusedAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Conv2d(8, 16, 1)
        self.proj = nn.Conv2d(8, 8, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(x).reshape(b, 2, 8, h * w).split((2, 2, 4), dim=2)
        attn = (q.transpose(-2, -1) @ k).softmax(dim=-1)
        return self.proj((v @ attn.transpose(-2, -1)).reshape(b, c, h, w))


def test_fused_attention_invalid_mapping_fails_early(monkeypatch):
    # A traversal guard, independent from the production check, keeps the
    # test bounded even if the graph starts exploring invalid operations again.
    original_add = Group.add_dep

    def bounded_add(group, dep, idxs):
        assert len(group) < 256 and len(idxs) <= 4096, "graph traversal did not stop"
        if dep.target.module is model.proj and dep.handler == tp.prune_conv_in_channels:
            assert all(0 <= index.idx < model.proj.in_channels for index in idxs), (
                "invalid projection indices reached the traversal queue"
            )
        return original_add(group, dep, idxs)

    monkeypatch.setattr(Group, "add_dep", bounded_add)
    model = FusedAttention().eval()
    x = torch.randn(1, 8, 4, 4)
    before = model(x).detach().clone()
    graph = tp.DependencyGraph().build_dependency(model, example_inputs=x)

    with pytest.raises(ValueError, match=r"proj.*\[0, 8\)"):
        graph.get_pruning_group(model.qkv, tp.prune_conv_out_channels, idxs=[0])

    torch.testing.assert_close(model(x), before)
    assert not graph.pruning_history()


@pytest.mark.parametrize("fn_name, index, width", [
    ("prune_linear_in_channels", -1, 3),
    ("prune_linear_in_channels", 3, 3),
    ("prune_linear_out_channels", -1, 5),
    ("prune_linear_out_channels", 5, 5),
])
def test_invalid_root_indices(fn_name, index, width):
    model = nn.Sequential(nn.Linear(3, 5), nn.Linear(5, 2))
    graph = tp.DependencyGraph().build_dependency(model, example_inputs=torch.randn(2, 3))
    with pytest.raises(ValueError, match=rf"0 .*\[0, {width}\)"):
        graph.get_pruning_group(model[0], getattr(tp, fn_name), idxs=[index])


def test_legal_flattened_conv_mapping_and_pruning():
    model = nn.Sequential(nn.Conv2d(2, 3, 1), nn.Flatten(), nn.Linear(12, 5))
    x = torch.randn(2, 2, 2, 2)
    graph = tp.DependencyGraph().build_dependency(model, example_inputs=x)
    group = graph.get_pruning_group(model[0], tp.prune_conv_out_channels, idxs=[2])
    mapped = {dep.target.module: idxs for dep, idxs in group}
    assert mapped[model[0]] == [2]
    assert mapped[model[2]] == [8, 9, 10, 11]
    assert graph.check_pruning_group(group)
    group.prune()
    assert model[0].out_channels == 2
    assert model[2].in_features == 8
    assert model(x).shape == (2, 5)


def test_full_width_group_remains_available_for_importance():
    model = nn.Sequential(nn.Linear(3, 5), nn.Linear(5, 2))
    graph = tp.DependencyGraph().build_dependency(model, example_inputs=torch.randn(2, 3))
    group = graph.get_pruning_group(model[0], tp.prune_linear_out_channels, idxs=range(5))
    assert group[0].idxs == list(range(5))
    assert not graph.check_pruning_group(group)


def test_explicitly_ignored_parameter_does_not_get_validated_or_pruned():
    class SpatialProjection(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(3, 8, 1)
            self.spatial = nn.Parameter(torch.eye(4))

        def forward(self, x):
            return self.conv(x) @ self.spatial

    model = SpatialProjection()
    x = torch.randn(2, 3, 4)
    before = model(x).detach().clone()
    original_parameter = model.spatial
    graph = tp.DependencyGraph().build_dependency(
        model,
        example_inputs=x,
        ignored_params=[model.spatial],
        unwrapped_parameters=[(model.spatial, -1)],
    )
    group = graph.get_pruning_group(model.conv, tp.prune_conv_out_channels, idxs=[6])
    assert all(dep.target.module is not model.spatial for dep, _ in group)
    assert graph.check_pruning_group(group)
    group.prune()
    assert model.spatial is original_parameter
    torch.testing.assert_close(model.spatial, torch.eye(4))
    torch.testing.assert_close(model(x), before[:, [0, 1, 2, 3, 4, 5, 7]])

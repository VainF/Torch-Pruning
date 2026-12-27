import copy

import pytest
import torch
from torch import nn

import torch_pruning as tp


@pytest.mark.parametrize("conv,ndim", [(nn.ConvTranspose1d, 1), (nn.ConvTranspose2d, 2), (nn.ConvTranspose3d, 3)])
@pytest.mark.parametrize("output", [False, True])
def test_grouped_transpose_channels_and_gradients(conv, ndim, output):
    layer = conv(8, 12, 2, stride=2, groups=2)
    x = torch.randn(2, 8, *([3] * ndim))
    # Each group loses one channel, at a different position in each group.
    if output:
        keep = [i for i in range(12) if i not in (1, 9)]
        expected = layer(x)[:, keep]
        expected.square().sum().backward()
        tp.prune_conv_out_channels(layer, [1, 9])
        assert layer.out_channels == 10
    else:
        keep = [i for i in range(8) if i not in (1, 6)]
        x[:, [1, 6]] = 0
        expected = layer(x)
        expected.square().sum().backward()
        tp.prune_conv_in_channels(layer, [1, 6])
        assert layer.in_channels == 6
        x = x[:, keep]

    actual = layer(x)
    torch.testing.assert_close(actual, expected)
    dw, db = layer.weight.grad, layer.bias.grad
    layer.zero_grad(set_to_none=True)
    actual.square().sum().backward()
    torch.testing.assert_close(layer.weight.grad, dw)
    torch.testing.assert_close(layer.bias.grad, db)


@pytest.mark.parametrize("prune", [tp.prune_conv_in_channels, tp.prune_conv_out_channels])
@pytest.mark.parametrize("repeated", [False, True])
def test_unbalanced_transpose_pruning(prune, repeated):
    layer = nn.ConvTranspose2d(8, 12, 1, groups=2)
    weight, bias = layer.weight, layer.bias
    offset = 4 if prune == tp.prune_conv_in_channels else 6
    with pytest.raises(ValueError):
        prune(layer, [0, 0, offset, offset + 1] if repeated else [0, 1])
    assert (layer.in_channels, layer.out_channels) == (8, 12)
    assert layer.weight is weight and layer.bias is bias


def test_grouped_transpose_importance():
    layer = nn.ConvTranspose2d(6, 12, 2, groups=3, bias=False)
    x = torch.randn(1, 6, 4, 4)
    dg = tp.DependencyGraph().build_dependency(layer, example_inputs=x)
    layer(x).square().mean().backward()
    # Select outputs from all three groups, including two with the same local index.
    idxs = [11, 1, 5]
    group = dg.get_pruning_group(layer, tp.prune_conv_out_channels, idxs=idxs)

    def filters(t):
        return torch.stack([t[4:, 3], t[:2, 1], t[2:4, 1]]).flatten(1)

    w, dw = filters(layer.weight), filters(layer.weight.grad)
    torch.testing.assert_close(tp.importance.GroupMagnitudeImportance(normalizer=None)(group), w.square().sum(1))
    torch.testing.assert_close(tp.importance.GroupTaylorImportance(normalizer=None)(group), (w * dw).abs().sum(1))
    hessian = tp.importance.GroupHessianImportance(normalizer=None)
    hessian.accumulate_grad(layer)
    torch.testing.assert_close(hessian(group), (w * dw).square().sum(1))
    assert group[0].idxs == idxs
    distances = torch.cdist(w.square(), w.square())
    torch.testing.assert_close(tp.importance.FPGMImportance(normalizer=None)(group), distances.sum(0))


def test_grouped_transpose_network():
    model = nn.Sequential(nn.Conv2d(3, 12, 1), nn.ConvTranspose2d(12, 18, 2, stride=2, groups=3),
                          nn.Conv2d(18, 5, 1))
    reference = copy.deepcopy(model)
    x = torch.randn(2, 3, 5, 5)
    pruner = tp.pruner.BasePruner(model, x, importance=tp.importance.GroupMagnitudeImportance(),
                                  pruning_ratio=0.5, ignored_layers=[model[-1]])
    pruner.step()
    assert model[0].out_channels == model[1].in_channels == 6
    assert model[1].out_channels == model[2].in_channels == 9
    removed = {name: idxs for name, _, idxs in pruner.pruning_history()}
    hidden = reference[0](x)
    hidden[:, removed["0"]] = 0
    upsampled = reference[1](hidden)
    upsampled[:, removed["1"]] = 0
    torch.testing.assert_close(model(x), reference[2](upsampled))


@pytest.mark.parametrize("conv", [nn.Conv2d, nn.ConvTranspose2d])
@pytest.mark.parametrize("cin,cout,groups,expected", [(12, 3, 3, (6, 3, 3)), (3, 12, 3, (3, 6, 3)), (4, 4, 4, (2, 2, 2))])
def test_one_channel_per_group(conv, cin, cout, groups, expected):
    model = nn.Sequential(nn.Conv2d(3, cin, 1), conv(cin, cout, 1, groups=groups), nn.Conv2d(cout, 5, 1))
    x = torch.randn(2, 3, 5, 5)
    pruner = tp.pruner.BasePruner(model, x, importance=tp.importance.GroupMagnitudeImportance(),
                                  pruning_ratio=0.5, ignored_layers=[model[-1]])
    pruner.step()
    assert (model[1].in_channels, model[1].out_channels, model[1].groups) == expected
    assert model(x).shape == (2, 5, 5, 5)


@pytest.mark.parametrize("prune,idxs", [(tp.prune_conv_in_channels, [2, 4]), (tp.prune_conv_out_channels, [2, 6])])
@pytest.mark.parametrize("train_weight,train_bias", [(False, False), (True, False), (False, True)])
def test_grouped_transpose_keeps_frozen_parameters(prune, idxs, train_weight, train_bias):
    layer = nn.ConvTranspose2d(8, 12, 1, groups=2)
    layer.weight.requires_grad_(train_weight)
    layer.bias.requires_grad_(train_bias)
    prune(layer, idxs)
    x = torch.ones(1, layer.in_channels, 1, 1, requires_grad=True)
    layer(x).sum().backward()
    assert x.grad is not None
    for param, trainable in [(layer.weight, train_weight), (layer.bias, train_bias)]:
        assert param.requires_grad == trainable
        assert (param.grad is not None) == trainable


@pytest.mark.parametrize("second", [nn.Conv2d, nn.ConvTranspose2d])
def test_different_group_counts(second):
    model = nn.Sequential(nn.ConvTranspose2d(12, 12, 1, groups=3, bias=False),
                          second(12, 12, 1, groups=2, bias=False))
    with torch.no_grad():
        model[0].weight.fill_(10)
        model[0].weight[:, 2:] = 0.1
        model[1].weight.fill_(1)
    x = torch.arange(1., 13.).view(1, 12, 1, 1)
    ref = copy.deepcopy(model)
    pruner = tp.pruner.BasePruner(model, x, importance=tp.importance.GroupMagnitudeImportance(),
                                  pruning_ratio=0.5, ignored_layers=[model[-1]])
    pruner.step()
    assert model[0].out_channels == model[1].in_channels == 6
    hidden = ref[0](x)
    hidden[:, pruner.pruning_history()[0][2]] = 0
    torch.testing.assert_close(model(x), ref[1](hidden))


def test_grouped_input_scores_do_not_count_other_groups():
    model = nn.Sequential(nn.ConvTranspose2d(6, 6, 1, groups=3, bias=False),
                          nn.Conv2d(6, 6, 1, groups=3, bias=False))
    with torch.no_grad():
        model[0].weight[:, 0], model[0].weight[:, 1] = 0.1, 1.0
        model[1].weight[:, 0], model[1].weight[:, 1] = 0.8, 0.1
    x = torch.eye(6).view(6, 6, 1, 1)
    expected = model[0](x).square().sum((0, 2, 3)) + model[1](x).square().sum((1, 2, 3))
    scorer = tp.importance.GroupMagnitudeImportance(normalizer=None, group_reduction="sum")
    pruner = tp.pruner.BasePruner(model, x, importance=scorer, pruning_ratio=0.5, ignored_layers=[model[-1]])
    group = pruner.DG.get_pruning_group(model[0], tp.prune_conv_out_channels, idxs=list(range(6)))
    torch.testing.assert_close(scorer(group), expected)
    pruner.step()
    assert pruner.pruning_history()[0][2] == [0, 2, 4]


@pytest.mark.parametrize("width", [7, 8])
def test_skip_unbalanced_branch_before_pruning(width):
    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.left = nn.Conv2d(4, width, 1)
            self.right = nn.Conv2d(4, width, 1)
            self.up = nn.ConvTranspose2d(2 * width, 4, 1, groups=2)

        def forward(self, x):
            return self.up(torch.cat((self.left(x), self.right(x)), dim=1))

    model = Decoder()
    x = torch.randn(2, 4, 3, 3)
    expected = model(x)
    pruner = tp.pruner.BasePruner(model, x, importance=tp.importance.GroupMagnitudeImportance(),
                                  pruning_ratio=0.5, ignored_layers=[model.up])
    pruner.step()
    assert not pruner.pruning_history()
    torch.testing.assert_close(model(x), expected)


def test_tensor_channel_indices():
    model = nn.Sequential(nn.ConvTranspose2d(8, 12, 1, groups=2), nn.Conv2d(12, 6, 1, groups=2))
    x = torch.randn(1, 8, 3, 3)
    removed = torch.tensor([2, 5, 7, 9])
    hidden = model[0](x)
    hidden[:, removed] = 0
    expected = model[1](hidden)
    dg = tp.DependencyGraph().build_dependency(model, example_inputs=x)
    group = dg.get_pruning_group(model[0], tp.prune_conv_out_channels, idxs=removed)
    assert dg.check_pruning_group(group)
    group.prune()
    assert model[0].out_channels == model[1].in_channels == 8
    torch.testing.assert_close(model(x), expected)

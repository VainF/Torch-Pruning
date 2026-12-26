import torch
from torchvision.models import alexnet
import sys, os

sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import torch_pruning as tp

def test_pruning_fn():
    model = alexnet()
    print("Before pruning: ")
    print(model.features[:4])
    print(model.features[0].weight.shape)
    print(model.features[3].weight.shape)

    tp.prune_conv_out_channels(model.features[0], idxs=[0, 1, 3, 4])
    tp.prune_conv_in_channels(model.features[3], idxs=[0, 1, 3, 4])

    print("\nAfter pruning: ")
    print(model.features[:4])
    print(model.features[0].weight.shape)
    print(model.features[3].weight.shape)


def test_pruning_preserves_requires_grad_per_parameter():
    layer = torch.nn.Linear(3, 4)
    layer.weight.requires_grad_(False)
    layer(torch.ones(3)).backward(torch.arange(4.0))

    tp.prune_linear_out_channels(layer, idxs=[1, 3])

    assert not layer.weight.requires_grad
    assert layer.bias.requires_grad
    torch.testing.assert_close(layer.bias.grad, torch.tensor([0., 2.]))

    layer.zero_grad()
    layer(torch.ones(3)).sum().backward()
    assert layer.weight.grad is None
    torch.testing.assert_close(layer.bias.grad, torch.ones(2))


if __name__=="__main__":
    test_pruning_fn()

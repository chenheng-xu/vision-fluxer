"""Size and cost of a model."""

import copy

import torch
from fvcore.nn import flop_count


def count_parameters(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_flops(model, size):
    """Multiply-adds of one image of `size` x `size` pixels.

    fvcore counts convolutions, linear layers and norms. It has no rule for FFTs, activations and
    products of two tensors, so their cost is not part of the number.
    """
    model = copy.deepcopy(model)
    image = torch.randn(1, 3, size, size, device=next(model.parameters()).device)
    counts, _ = flop_count(model, (image,))
    return sum(counts.values()) * 1e9

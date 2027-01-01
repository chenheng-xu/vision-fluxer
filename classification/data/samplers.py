# Adapted from Swin Transformer (https://github.com/microsoft/Swin-Transformer).
# Copyright (c) 2021 Microsoft, MIT License, written by Ze Liu
"""Sampler for images that are spread over the processes."""

import torch


class SubsetRandomSampler(torch.utils.data.Sampler):
    """Random order of the given indices, without replacement."""

    def __init__(self, indices):
        self.indices = indices

    def __iter__(self):
        return (self.indices[i] for i in torch.randperm(len(self.indices)))

    def __len__(self):
        return len(self.indices)

    def set_epoch(self, epoch):
        """Nothing to do: the order comes from the global random state."""

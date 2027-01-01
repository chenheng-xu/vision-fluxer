# Adapted from Swin Transformer (https://github.com/microsoft/Swin-Transformer).
# Copyright (c) 2021 Microsoft, MIT License, written by Ze Liu
"""Datasets, augmentation and data loaders for training and testing."""

import os

import numpy as np
import timm.data.transforms as timm_transforms
import torch.distributed as dist
from timm.data import Mixup, create_transform
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.utils.data import DataLoader, DistributedSampler, SequentialSampler
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from .imagenet22k import ImageNet22K
from .samplers import SubsetRandomSampler
from .zip_folder import ZipImageFolder

INTERPOLATIONS = {
    'bicubic': InterpolationMode.BICUBIC,
    'lanczos': InterpolationMode.LANCZOS,
    'hamming': InterpolationMode.HAMMING,
}


def interpolation_mode(name):
    """The mode of torchvision for the name of an interpolation; bilinear if it is not listed."""
    return INTERPOLATIONS.get(name, InterpolationMode.BILINEAR)


# Early versions of timm return modes of PIL here, which torchvision no longer takes.
timm_transforms._pil_interp = interpolation_mode


def build_loader(config):
    """Datasets and loaders for training and testing, and the function that mixes a batch.

    Sets `config.MODEL.NUM_CLASSES` from the dataset.
    """
    config.defrost()
    dataset_train, config.MODEL.NUM_CLASSES = build_dataset(config, is_train=True)
    config.freeze()
    dataset_val, _ = build_dataset(config, is_train=False)

    rank, world_size = dist.get_rank(), dist.get_world_size()
    if config.DATA.ZIP_MODE and config.DATA.CACHE_MODE == 'part':
        # Each process draws from the images that it holds in memory.
        sampler_train = SubsetRandomSampler(np.arange(rank, len(dataset_train), world_size))
    else:
        sampler_train = DistributedSampler(dataset_train, world_size, rank, shuffle=True)
    if config.TEST.SEQUENTIAL:
        sampler_val = SequentialSampler(dataset_val)
    else:
        sampler_val = DistributedSampler(dataset_val, shuffle=config.TEST.SHUFFLE)

    def loader(dataset, sampler, drop_last):
        return DataLoader(
            dataset,
            sampler=sampler,
            batch_size=config.DATA.BATCH_SIZE,
            num_workers=config.DATA.NUM_WORKERS,
            pin_memory=config.DATA.PIN_MEMORY,
            drop_last=drop_last,
        )

    loader_train = loader(dataset_train, sampler_train, drop_last=True)
    loader_val = loader(dataset_val, sampler_val, drop_last=False)
    return dataset_train, dataset_val, loader_train, loader_val, build_mixup(config)


def build_mixup(config):
    """Mixup and CutMix of a batch with smoothed labels, or None if both are off."""
    aug = config.AUG
    if aug.MIXUP <= 0 and aug.CUTMIX <= 0 and aug.CUTMIX_MINMAX is None:
        return None
    return Mixup(
        mixup_alpha=aug.MIXUP,
        cutmix_alpha=aug.CUTMIX,
        cutmix_minmax=aug.CUTMIX_MINMAX,
        prob=aug.MIXUP_PROB,
        switch_prob=aug.MIXUP_SWITCH_PROB,
        mode=aug.MIXUP_MODE,
        label_smoothing=config.MODEL.LABEL_SMOOTHING,
        num_classes=config.MODEL.NUM_CLASSES,
    )


def build_dataset(config, is_train):
    """The dataset with its transform, and its number of classes."""
    transform = build_transform(config, is_train)
    root = config.DATA.DATA_PATH
    if config.DATA.DATASET == 'imagenet':
        split = 'train' if is_train else 'val'
        if config.DATA.ZIP_MODE:
            cache = config.DATA.CACHE_MODE if is_train else 'part'
            return ZipImageFolder(root, split, transform, cache), 1000
        return datasets.ImageFolder(os.path.join(root, split), transform=transform), 1000
    if config.DATA.DATASET == 'imagenet22K':
        split = 'train' if is_train else 'val'
        return ImageNet22K(root, f'ILSVRC2011fall_whole_map_{split}.txt', transform), 21841
    raise ValueError(f'unknown dataset: {config.DATA.DATASET}')


def build_transform(config, is_train):
    """Augmentation for training, or resize, crop and normalization for testing."""
    size = config.DATA.IMG_SIZE
    small = size <= 32
    if is_train:
        aug = config.AUG
        transform = create_transform(
            input_size=size,
            is_training=True,
            color_jitter=aug.COLOR_JITTER if aug.COLOR_JITTER > 0 else None,
            auto_augment=aug.AUTO_AUGMENT if aug.AUTO_AUGMENT != 'none' else None,
            re_prob=aug.REPROB,
            re_mode=aug.REMODE,
            re_count=aug.RECOUNT,
            interpolation=config.DATA.INTERPOLATION,
        )
        if small:
            transform.transforms[0] = transforms.RandomCrop(size, padding=4)
        return transform

    steps = []
    if not small:
        mode = interpolation_mode(config.DATA.INTERPOLATION)
        if config.TEST.CROP:
            steps.append(transforms.Resize(int((256 / 224) * size), interpolation=mode))
            steps.append(transforms.CenterCrop(size))
        else:
            steps.append(transforms.Resize((size, size), interpolation=mode))
    steps.append(transforms.ToTensor())
    steps.append(transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
    return transforms.Compose(steps)

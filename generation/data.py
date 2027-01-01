"""ImageNet for the training of DiF, in an order that a stopped run can go on with."""

import itertools
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import BatchSampler, DataLoader, Dataset, DistributedSampler


def index_images(root, path):
    """Write the relative paths and the labels of all images below `root` to an npz file.

    `root` has one folder per class. The label is the place of the folder in alphabetical order.
    """
    paths, labels = [], []
    for label, folder in enumerate(
        sorted(entry.name for entry in os.scandir(root) if entry.is_dir())
    ):
        names = sorted(entry.name for entry in os.scandir(Path(root) / folder))
        names = [name for name in names if name.lower().endswith(('.jpeg', '.jpg', '.png'))]
        paths.extend(f'{folder}/{name}' for name in names)
        labels.extend([label] * len(names))
    partial = Path(path).with_suffix('.partial.npz')
    np.savez(partial, paths=np.asarray(paths, dtype='S'), labels=np.asarray(labels))
    partial.replace(path)


def center_crop(image, size):
    """Scale the short side of a PIL image to `size` and crop the center, as ADM does."""
    while min(*image.size) >= 2 * size:
        image = image.resize(tuple(x // 2 for x in image.size), resample=Image.BOX)
    scale = size / min(*image.size)
    image = image.resize(tuple(round(x * scale) for x in image.size), resample=Image.BICUBIC)
    pixels = np.array(image)
    top = (pixels.shape[0] - size) // 2
    left = (pixels.shape[1] - size) // 2
    return Image.fromarray(pixels[top : top + size, left : left + size])


class ImageNet(Dataset):
    """Images [3, 256, 256] in [-1, 1] with their labels, half of them flipped.

    Seed, epoch and number of the image decide about the flip, so it does not depend on the
    process that loads the image.
    """

    def __init__(self, root, index, seed):
        with np.load(index) as arrays:
            self.paths, self.labels = arrays['paths'], arrays['labels']
        self.root = Path(root)
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, number):
        with Image.open(self.root / self.paths[number].decode()) as image:
            image = center_crop(image.convert('RGB'), 256)
        if random.Random(f'{self.seed}:{self.epoch}:{number}').random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)
        return pixels.float().div_(127.5).sub_(1), int(self.labels[number])


class BatchesFrom:
    """The batches of a sampler without the first `start` ones."""

    def __init__(self, batches, start):
        self.batches = batches
        self.start = start

    def __iter__(self):
        return itertools.islice(iter(self.batches), self.start, None)

    def __len__(self):
        return len(self.batches) - self.start


def training_batches(dataset, batch_size, rank, world_size, workers, step):
    """Endless batches of images and labels for one process, from the training step `step` on.

    `batch_size` counts the images of all processes. Every epoch has its own order, and its last
    incomplete batch is dropped.
    """
    steps_per_epoch = len(dataset) // batch_size
    while True:
        dataset.epoch, done = divmod(step, steps_per_epoch)
        sampler = DistributedSampler(
            dataset, world_size, rank, shuffle=True, seed=dataset.seed, drop_last=True
        )
        sampler.set_epoch(dataset.epoch)
        batches = BatchSampler(sampler, batch_size // world_size, drop_last=True)
        loader = DataLoader(
            dataset,
            batch_sampler=BatchesFrom(batches, done),
            num_workers=workers,
            pin_memory=True,
            generator=torch.Generator().manual_seed(dataset.seed + rank),
            multiprocessing_context='spawn' if workers else None,
        )
        for batch in itertools.islice(loader, steps_per_epoch - done):
            yield batch
            step += 1

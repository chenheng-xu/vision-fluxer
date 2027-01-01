# Adapted from Swin Transformer (https://github.com/microsoft/Swin-Transformer).
# Copyright (c) 2021 Microsoft, MIT License, written by Ze Liu
"""ImageNet-1K in one zip file per split, which is faster than folders on a network drive."""

import io
import os
import time
import zipfile

import torch.distributed as dist
from PIL import Image, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True


class ZipImageFolder(Dataset):
    """Images of `<split>.zip` with the labels of `<split>_map.txt`.

    Each line of the list holds the path of an image inside the zip file and its label, separated
    by a tab. `cache` says which images the process reads into memory first: 'no', 'part' (every
    n-th one with n processes) or 'full'.
    """

    def __init__(self, root, split, transform, cache='no'):
        assert cache in ('no', 'part', 'full'), cache
        self.zip_path = os.path.join(root, f'{split}.zip')
        self.transform = transform
        self.zip_file = None
        with open(os.path.join(root, f'{split}_map.txt')) as f:
            lines = [line.split('\t') for line in f]
        self.samples = [(line[0], int(line[1])) for line in lines]
        if cache != 'no':
            self.read_into_memory(part=cache == 'part')

    def read(self, name):
        """The bytes of one file. Every process opens the zip file for itself."""
        if self.zip_file is None:
            self.zip_file = zipfile.ZipFile(self.zip_path)
        return self.zip_file.read(name.strip('/'))

    def read_into_memory(self, part):
        """Replace the names of the images by their bytes."""
        rank, world_size = dist.get_rank(), dist.get_world_size()
        total, start = len(self.samples), time.time()
        for index, (name, label) in enumerate(self.samples):
            if index % max(total // 10, 1) == 0:
                print(f'rank {rank} read {index}/{total} images in {time.time() - start:.0f} s')
            if not part or index % world_size == rank:
                self.samples[index] = (self.read(name), label)
        self.zip_file = None

    def __getitem__(self, index):
        image, label = self.samples[index]
        if isinstance(image, str):
            image = self.read(image)
        return self.transform(Image.open(io.BytesIO(image)).convert('RGB')), label

    def __len__(self):
        return len(self.samples)

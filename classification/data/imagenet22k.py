# Adapted from Swin Transformer (https://github.com/microsoft/Swin-Transformer).
# Copyright (c) 2021 Microsoft, MIT License, written by Ze Liu
"""ImageNet-22K."""

import json
import os
import warnings

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

warnings.filterwarnings('ignore', '(Possibly )?corrupt EXIF data', UserWarning)


class ImageNet22K(Dataset):
    """Images and labels from a list [[path, label], ...] in a json file.

    21841 of the 21843 classes have images; the list maps class 21841 to 9205 and 21842 to 15027,
    see https://github.com/google-research/big_transfer/issues/7.
    """

    def __init__(self, root, list_file, transform):
        self.root = root
        self.transform = transform
        with open(os.path.join(root, list_file)) as f:
            self.samples = json.load(f)

    @staticmethod
    def load_image(path):
        """The image as PIL, or random pixels if the file is broken."""
        try:
            return Image.open(path)
        except OSError:
            print('cannot read', path)
            return Image.fromarray(np.uint8(np.random.rand(224, 224, 3) * 255))

    def __getitem__(self, index):
        path, label = self.samples[index][:2]
        image = self.load_image(os.path.join(self.root, path)).convert('RGB')
        return self.transform(image), int(label)

    def __len__(self):
        return len(self.samples)

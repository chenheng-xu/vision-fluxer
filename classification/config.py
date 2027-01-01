# Adapted from Swin Transformer (https://github.com/microsoft/Swin-Transformer).
# Copyright (c) 2021 Microsoft, MIT License, written by Ze Liu
"""The options of training and testing a classifier, with their defaults.

A file of configs/ overrides the defaults, and the command line overrides both.
"""

import functools
import os

import yaml
from yacs.config import CfgNode as CN

_C = CN()
# Config files that a file builds on, relative to it.
_C.BASE = ['']

_C.DATA = CN()
# Images per GPU and step.
_C.DATA.BATCH_SIZE = 128
_C.DATA.DATA_PATH = ''
# 'imagenet' (ImageNet-1K) or 'imagenet22K'.
_C.DATA.DATASET = 'imagenet'
_C.DATA.IMG_SIZE = 224
# 'bicubic', 'bilinear', 'lanczos', 'hamming', or 'random' in training.
_C.DATA.INTERPOLATION = 'bicubic'
# Read ImageNet-1K from train.zip and val.zip with their lists of files instead of from folders.
_C.DATA.ZIP_MODE = False
# What a process keeps in memory with ZIP_MODE: 'no', 'part' (its share of the images) or 'full'.
_C.DATA.CACHE_MODE = 'part'
_C.DATA.PIN_MEMORY = True
# Worker processes of the data loader per GPU.
_C.DATA.NUM_WORKERS = 8

_C.MODEL = CN()
_C.MODEL.TYPE = 'vif'
# Part of the path of the output folder.
_C.MODEL.NAME = 'tiny'
# Checkpoint whose weights the model starts from.
_C.MODEL.PRETRAINED = ''
# Checkpoint of a run to go on with.
_C.MODEL.RESUME = ''
# Set from the dataset.
_C.MODEL.NUM_CLASSES = 1000
# Dropout after the embedding.
_C.MODEL.DROP_RATE = 0.0
# Stochastic depth of the last block; the rate grows linearly from 0.
_C.MODEL.DROP_PATH_RATE = 0.1
_C.MODEL.LABEL_SMOOTHING = 0.1

_C.MODEL.VIF = CN()
_C.MODEL.VIF.IN_CHANNELS = 3
# Blocks of the four stages.
_C.MODEL.VIF.DEPTHS = [2, 4, 8, 4]
# Channels of the first stage. Every further stage has twice as many.
_C.MODEL.VIF.EMBED_DIM = 72
# Width of the FFN over the width of the stage, before the gate takes 2 / 3 of it.
_C.MODEL.VIF.FFN_RATIO = [8.0, 8.0, 4.0, 4.0]
# Width inside the fluxer over the width of the stage.
_C.MODEL.VIF.EXPAND_RATIO = [1.0, 1.0, 1.0, 1.0]

_C.TRAIN = CN()
_C.TRAIN.START_EPOCH = 0
_C.TRAIN.EPOCHS = 300
_C.TRAIN.WARMUP_EPOCHS = 20
_C.TRAIN.WEIGHT_DECAY = 0.05
# Learning rates for 512 images per step. main.py scales them with the global batch size.
_C.TRAIN.BASE_LR = 5e-4
_C.TRAIN.WARMUP_LR = 5e-7
_C.TRAIN.MIN_LR = 5e-6
# Largest norm of the gradient.
_C.TRAIN.CLIP_GRAD = 5.0
# Go on from the newest checkpoint in the output folder.
_C.TRAIN.AUTO_RESUME = True
_C.TRAIN.ACCUMULATION_STEPS = 1
# Compute the blocks again in the backward pass, which saves memory.
_C.TRAIN.USE_CHECKPOINT = False
# Weight of the MESA loss, the cross-entropy with the predictions of the averaged model. It starts
# after a quarter of the epochs; 0 or less turns it off.
_C.TRAIN.MESA = -1.0
# Decay of the moving average of the weights; 0 turns it off.
_C.TRAIN.EMA_DECAY = 0.9999

_C.TRAIN.LR_SCHEDULER = CN()
# 'cosine', 'linear', 'step' or 'multistep'.
_C.TRAIN.LR_SCHEDULER.NAME = 'cosine'
# Epochs between two steps and the factor of a step, for 'step'.
_C.TRAIN.LR_SCHEDULER.DECAY_EPOCHS = 30
_C.TRAIN.LR_SCHEDULER.DECAY_RATE = 0.1
# Start the cosine after the warmup instead of together with it.
_C.TRAIN.LR_SCHEDULER.WARMUP_PREFIX = True
# Factor of a step and the epochs of the steps, for 'multistep'.
_C.TRAIN.LR_SCHEDULER.GAMMA = 0.1
_C.TRAIN.LR_SCHEDULER.MULTISTEPS = []

_C.TRAIN.OPTIMIZER = CN()
# 'adamw' or 'sgd'.
_C.TRAIN.OPTIMIZER.NAME = 'adamw'
_C.TRAIN.OPTIMIZER.EPS = 1e-8
_C.TRAIN.OPTIMIZER.BETAS = (0.9, 0.999)
# Momentum of SGD.
_C.TRAIN.OPTIMIZER.MOMENTUM = 0.9

_C.AUG = CN()
_C.AUG.COLOR_JITTER = 0.4
# Policy of AutoAugment or RandAugment in the notation of timm, or 'none'.
_C.AUG.AUTO_AUGMENT = 'rand-m9-mstd0.5-inc1'
# Random erasing: probability, fill and number of boxes.
_C.AUG.REPROB = 0.25
_C.AUG.REMODE = 'pixel'
_C.AUG.RECOUNT = 1
# Mixup and CutMix: their alphas (0 turns one off), or the range of the ratio of CutMix.
_C.AUG.MIXUP = 0.8
_C.AUG.CUTMIX = 1.0
_C.AUG.CUTMIX_MINMAX = None
# Probability of using one of them, and of CutMix when both are on.
_C.AUG.MIXUP_PROB = 1.0
_C.AUG.MIXUP_SWITCH_PROB = 0.5
# Draw the ratio per 'batch', 'pair' or 'elem'.
_C.AUG.MIXUP_MODE = 'batch'

_C.TEST = CN()
# Resize the short side to 256 / 224 of the image size and crop the center.
_C.TEST.CROP = True
# Every process tests all images instead of its share.
_C.TEST.SEQUENTIAL = False
_C.TEST.SHUFFLE = False

# Automatic mixed precision.
_C.AMP_ENABLE = True
# The output folder is <OUTPUT>/<MODEL.NAME>/<TAG>.
_C.OUTPUT = ''
_C.TAG = ''
# Steps between two lines of the log.
_C.PRINT_FREQ = 10
_C.SEED = 0
# Test the checkpoint and stop.
_C.EVAL_MODE = False
# Measure the throughput and stop.
_C.THROUGHPUT_MODE = False

# Options of the command line that set one key each.
ARGUMENTS = {
    'batch_size': 'DATA.BATCH_SIZE',
    'data_path': 'DATA.DATA_PATH',
    'zip': 'DATA.ZIP_MODE',
    'cache_mode': 'DATA.CACHE_MODE',
    'pretrained': 'MODEL.PRETRAINED',
    'resume': 'MODEL.RESUME',
    'accumulation_steps': 'TRAIN.ACCUMULATION_STEPS',
    'use_checkpoint': 'TRAIN.USE_CHECKPOINT',
    'optim': 'TRAIN.OPTIMIZER.NAME',
    'output': 'OUTPUT',
    'tag': 'TAG',
    'eval': 'EVAL_MODE',
    'throughput': 'THROUGHPUT_MODE',
}


def merge_file(config, path):
    """Merge a config file into `config`, after the files it builds on."""
    with open(path) as f:
        bases = (yaml.safe_load(f) or {}).get('BASE', [''])
    for base in filter(None, bases):
        merge_file(config, os.path.join(os.path.dirname(path), base))
    print(f'=> merge config from {path}')
    config.merge_from_file(path)


def get_config(args):
    """The config for the options `args` of the command line.

    `args.cfg` is the config file and `args.opts` a list of further keys and values. The other
    options count only if they are set.
    """
    config = _C.clone()
    merge_file(config, args.cfg)
    if args.opts:
        config.merge_from_list(args.opts)
    for name, key in ARGUMENTS.items():
        value = getattr(args, name, None)
        if value:
            *groups, option = key.split('.')
            functools.reduce(getattr, groups, config)[option] = value
    if getattr(args, 'disable_amp', False):
        config.AMP_ENABLE = False
    config.OUTPUT = os.path.join(config.OUTPUT, config.MODEL.NAME, config.TAG)
    config.freeze()
    return config

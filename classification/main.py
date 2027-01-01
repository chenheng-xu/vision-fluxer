# Adapted from Swin Transformer (https://github.com/microsoft/Swin-Transformer).
# Copyright (c) 2021 Microsoft, MIT License, written by Ze Liu
r"""Train and test ViF on ImageNet, with one process per GPU.

Train, and go on from the newest checkpoint if the output folder has one:

    torchrun --nproc_per_node=8 main.py --cfg configs/vif/vif_tiny.yaml \
        --data-path <ImageNet>

Test a checkpoint, or measure the throughput on one GPU:

    torchrun --nproc_per_node=8 main.py --cfg configs/vif/vif_tiny.yaml \
        --data-path <ImageNet> --pretrained outputs/tiny/best_ckpt_ema.pth --eval
    torchrun --nproc_per_node=1 main.py --cfg configs/vif/vif_tiny.yaml \
        --data-path <ImageNet> --throughput

The folder <output>/<model>/<tag>, here outputs/tiny, holds the config, the logs and three
checkpoints: the latest epoch (latest_ckpt), and the epochs with the best accuracy of the model
(best_ckpt) and of its moving average (best_ckpt_ema).
"""

import argparse
import datetime
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.utils import AverageMeter, ModelEma, accuracy
from torch.utils.tensorboard import SummaryWriter

from config import get_config
from data import build_loader
from models import build_model
from utils import checkpoint
from utils.complexity import count_flops, count_parameters
from utils.logger import create_logger
from utils.lr_scheduler import build_scheduler
from utils.optimizer import LossScaler, build_optimizer


def parse_args():
    """The options of the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add('--cfg', required=True, help='config file')
    add('--opts', nargs='+', help='further options of the config as KEY VALUE pairs')
    add('--data-path', required=True, help='folder of the dataset')
    add('--output', default='outputs', help='the output folder is <output>/<model>/<tag>')
    add('--tag', help='name of the run, for several runs of one model')
    add('--batch-size', type=int, help='images per GPU')
    add('--accumulation-steps', type=int, help='batches per step of the optimizer')
    add('--optim', choices=['adamw', 'sgd'])
    add('--zip', action='store_true', help='read the images from zip files')
    add('--cache-mode', choices=['no', 'part', 'full'], help='images in memory with --zip')
    add('--pretrained', help='checkpoint whose weights the model starts from')
    add('--resume', help='checkpoint of a run to go on with')
    add('--use-checkpoint', action='store_true', help='save memory, compute the blocks twice')
    add('--disable-amp', action='store_true', help='train in FP32')
    add('--eval', action='store_true', help='test the checkpoint and stop')
    add('--throughput', action='store_true', help='measure the throughput and stop')
    return parser.parse_args()


def setup(config):
    """Start the process group, seed this process and scale the learning rates.

    The rates of the config are for 512 images per step.
    """
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    seed = config.SEED + dist.get_rank()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True

    images = config.DATA.BATCH_SIZE * dist.get_world_size()
    config.defrost()
    for name in ('BASE_LR', 'WARMUP_LR', 'MIN_LR'):
        rate = config.TRAIN[name] * images / 512.0
        config.TRAIN[name] = rate * config.TRAIN.ACCUMULATION_STEPS
    config.freeze()


def main(config):
    """Train, test or time the model that `config` describes."""
    rank = dist.get_rank()
    os.makedirs(config.OUTPUT, exist_ok=True)
    logger = create_logger(config.OUTPUT, rank, config.MODEL.NAME)
    dataset_train, dataset_val, loader_train, loader_val, mixup = build_loader(config)
    logger.info(f'{len(dataset_train)} images for training, {len(dataset_val)} for testing')

    model = build_model(config).cuda()
    if rank == 0:
        with open(os.path.join(config.OUTPUT, 'config.yaml'), 'w') as f:
            f.write(config.dump())
        logger.info(f'config:\n{config.dump()}\n{model}')
        logger.info(f'number of params: {count_parameters(model)}')
        logger.info(f'number of GFLOPs: {count_flops(model, config.DATA.IMG_SIZE) / 1e9}')

    # The average is a copy of the model on the GPU, made before DDP wraps the model.
    model_ema = ModelEma(model, config.TRAIN.EMA_DECAY) if config.TRAIN.EMA_DECAY > 0 else None
    optimizer = build_optimizer(config, model)
    ddp_model = torch.nn.parallel.DistributedDataParallel(model, broadcast_buffers=False)
    scaler = LossScaler()
    steps_per_epoch = len(loader_train) // config.TRAIN.ACCUMULATION_STEPS
    scheduler = build_scheduler(config, optimizer, steps_per_epoch)

    def test():
        """Top-1 accuracies of the model and of its average."""
        results = []
        for name, net in (('model', ddp_model), ('average', model_ema and model_ema.ema)):
            top1 = validate(config, loader_val, net, logger) if net is not None else 0.0
            logger.info(f'top-1 accuracy of the {name}: {top1:.2f}%')
            results.append(top1)
        return results

    if config.THROUGHPUT_MODE:
        return throughput(loader_val, model, logger)

    newest = checkpoint.newest(config.OUTPUT) if config.TRAIN.AUTO_RESUME else None
    if config.EVAL_MODE:
        path = config.MODEL.PRETRAINED or config.MODEL.RESUME or newest
        if not path:
            raise ValueError('--eval needs a checkpoint: --pretrained or --resume')
        checkpoint.load_weights(path, model, model_ema, logger)
        return test()
    start_epoch, best, best_ema = config.TRAIN.START_EPOCH, 0.0, 0.0
    if newest or config.MODEL.RESUME:
        start_epoch, best, best_ema = checkpoint.resume(
            newest or config.MODEL.RESUME, model, model_ema, optimizer, scaler, logger
        )
    elif config.MODEL.PRETRAINED:
        checkpoint.load_weights(config.MODEL.PRETRAINED, model, model_ema, logger)

    def save(name, epoch):
        if rank == 0:
            checkpoint.save(
                os.path.join(config.OUTPUT, f'{name}.pth'),
                config,
                epoch,
                model,
                model_ema,
                optimizer,
                scaler,
                best,
                best_ema,
            )

    writer = SummaryWriter(os.path.join(config.OUTPUT, 'tensorboard')) if rank == 0 else None
    start = time.time()
    for epoch in range(start_epoch, config.TRAIN.EPOCHS):
        loader_train.sampler.set_epoch(epoch)
        train_one_epoch(
            config,
            ddp_model,
            model_ema,
            loader_train,
            mixup,
            optimizer,
            scheduler,
            scaler,
            epoch,
            logger,
        )
        save('latest_ckpt', epoch)
        top1, top1_ema = test()
        if writer is not None:
            writer.add_scalar('Accuracy/val', top1, epoch)
            writer.add_scalar('Accuracy_ema/val', top1_ema, epoch)
        if top1 > best:
            best = top1
            save('best_ckpt', epoch)
        if top1_ema > best_ema:
            best_ema = top1_ema
            save('best_ckpt_ema', epoch)
        logger.info(f'best top-1 accuracy: {best:.2f}%, of the average: {best_ema:.2f}%')
    if writer is not None:
        writer.close()
    logger.info(f'training time {datetime.timedelta(seconds=int(time.time() - start))}')


def build_criterion(config):
    """Cross-entropy, with smoothed labels unless the mixing of the batch smooths them."""
    if config.AUG.MIXUP > 0:
        return SoftTargetCrossEntropy()
    if config.MODEL.LABEL_SMOOTHING > 0:
        return LabelSmoothingCrossEntropy(smoothing=config.MODEL.LABEL_SMOOTHING)
    return torch.nn.CrossEntropyLoss()


def train_one_epoch(
    config, model, model_ema, loader, mixup, optimizer, scheduler, scaler, epoch, logger
):
    """One pass over the training images.

    After a quarter of the epochs the loss gets the MESA term: the cross-entropy with the
    predictions of the moving average, times `config.TRAIN.MESA`.
    """
    model.train()
    optimizer.zero_grad()
    criterion = build_criterion(config)
    accumulate = config.TRAIN.ACCUMULATION_STEPS
    mesa = config.TRAIN.MESA if epoch >= int(0.25 * config.TRAIN.EPOCHS) else 0.0
    steps = len(loader)
    meters = {name: AverageMeter() for name in ('time', 'data', 'loss', 'grad_norm', 'loss_scale')}
    start = end = time.time()
    for index, (images, targets) in enumerate(loader):
        torch.cuda.reset_peak_memory_stats()
        images = images.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)
        if mixup is not None:
            images, targets = mixup(images, targets)
        meters['data'].update(time.time() - end)

        with torch.cuda.amp.autocast(enabled=config.AMP_ENABLE):
            outputs = model(images)
            if mesa > 0:
                with torch.inference_mode():
                    soft_targets = model_ema.ema(images).softmax(dim=-1)
                # The backward pass accepts a tensor from the inference mode only as a copy.
                mesa_loss = criterion(outputs, soft_targets.clone()) * mesa
        loss = criterion(outputs, targets)
        if mesa > 0:
            loss = loss + mesa_loss
        loss = loss / accumulate

        update = (index + 1) % accumulate == 0
        norm = scaler(loss, optimizer, model.parameters(), config.TRAIN.CLIP_GRAD, update)
        if update:
            optimizer.zero_grad()
            scheduler.step_update((epoch * steps + index) // accumulate)
            if model_ema is not None:
                model_ema.update(model)
            meters['grad_norm'].update(norm)

        torch.cuda.synchronize()
        meters['loss'].update(loss.item(), targets.size(0))
        meters['loss_scale'].update(scaler.scale())
        meters['time'].update(time.time() - end)
        end = time.time()
        if index % config.PRINT_FREQ == 0:
            left = datetime.timedelta(seconds=int(meters['time'].avg * (steps - index)))
            values = ' '.join(f'{k} {m.val:.4f} ({m.avg:.4f})' for k, m in meters.items())
            logger.info(
                f'train [{epoch}/{config.TRAIN.EPOCHS}][{index}/{steps}] eta {left} '
                f'lr {optimizer.param_groups[0]["lr"]:.6f} {values} '
                f'mem {torch.cuda.max_memory_allocated() / 2**20:.0f}MB'
            )
    taken = datetime.timedelta(seconds=int(time.time() - start))
    logger.info(f'epoch {epoch} took {taken}')


@torch.no_grad()
def validate(config, loader, model, logger):
    """Top-1 accuracy over the test images in percent, averaged over the processes."""
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    meters = {name: AverageMeter() for name in ('loss', 'top1', 'top5')}
    for index, (images, targets) in enumerate(loader):
        images = images.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)
        with torch.cuda.amp.autocast(enabled=config.AMP_ENABLE):
            outputs = model(images)
        top1, top5 = accuracy(outputs, targets, topk=(1, 5))
        for name, value in (('loss', criterion(outputs, targets)), ('top1', top1), ('top5', top5)):
            value = value.clone()
            dist.all_reduce(value)
            meters[name].update(value.item() / dist.get_world_size(), targets.size(0))
        if index % config.PRINT_FREQ == 0:
            values = ' '.join(f'{k} {m.val:.3f} ({m.avg:.3f})' for k, m in meters.items())
            logger.info(f'test [{index}/{len(loader)}] {values}')
    return meters['top1'].avg


@torch.no_grad()
def throughput(loader, model, logger, warmup=50, repeats=30):
    """Images per second and memory for the first test batch, in mixed precision."""
    model.eval()
    images = next(iter(loader))[0].cuda(non_blocking=True)

    def run(times):
        for _ in range(times):
            with torch.cuda.amp.autocast():
                model(images)
        torch.cuda.synchronize()

    run(warmup)
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    run(repeats)
    rate = repeats * len(images) / (time.time() - start)
    memory = torch.cuda.max_memory_allocated() / 2**20
    logger.info(f'batch of {len(images)}: {rate:.1f} images/s, {memory:.0f} MB')


if __name__ == '__main__':
    # Workers that are forked after CUDA has started can hang.
    torch.multiprocessing.set_start_method('spawn', force=True)
    config = get_config(parse_args())
    setup(config)
    main(config)
    dist.destroy_process_group()

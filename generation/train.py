r"""Train DiF on ImageNet at 256 x 256, with one process per GPU.

    torchrun --nproc_per_node=4 train.py --model DiF-S/2 \
        --data-path <ImageNet>/train --vae <sd-vae-ft-mse> --output runs/dif_s2

The same command goes on from <output>/latest.pt if that file exists. With the same number of
processes the run then continues as if it had not stopped. <output> also gets a checkpoint every
`--keep-every` steps (0050000.pt, ...) and the log train.jsonl.
"""

import argparse
import json
import os
import time
from copy import deepcopy
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from common import LATENT_SCALE, gather, load_autoencoder, rng_state, seed_all, set_rng_state, setup
from data import ImageNet, index_images, training_batches
from dif import SIZES, build_model
from third_party.dit.diffusion import create_diffusion


def parse_args():
    """The options of the command line; the defaults are the settings of the paper."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add('--model', default='DiF-S/2', choices=SIZES)
    add('--ffn', default='gated', choices=['gated', 'plain'], help='FFN of ViF or of DiT')
    add('--data-path', required=True, help='training images, one folder per class')
    add('--vae', required=True, help='folder of the autoencoder')
    add('--output', required=True, type=Path, help='folder of the run')
    add('--steps', type=int, default=400_000)
    add('--batch-size', type=int, default=256, help='images per step over all GPUs')
    add('--lr', type=float, default=1e-4)
    add('--ema-decay', type=float, default=0.9999, help='decay of the averaged weights')
    add('--vae-batch', type=int, default=8, help='images that the autoencoder takes at once')
    add('--workers', type=int, default=2, help='data loading processes per GPU')
    add('--seed', type=int, default=42)
    add('--log-every', type=int, default=100)
    add('--save-every', type=int, default=5000, help='steps between two versions of latest.pt')
    add('--keep-every', type=int, default=50_000, help='steps between two kept checkpoints')
    return parser.parse_args()


def encode(vae, images, batch):
    """Sample the latents of images, [B, 3, 256, 256] -> [B, 4, 32, 32]."""
    parts = [vae.encode(part).latent_dist.sample() for part in images.split(batch)]
    return torch.cat(parts) * LATENT_SCALE


@torch.no_grad()
def update_average(average, model, decay):
    """Move the averaged weights towards the model."""
    for a, p in zip(average.parameters(), model.parameters()):
        a.mul_(decay).add_(p, alpha=1 - decay)


def save(path, state):
    """Write a checkpoint. A break during the writing leaves the earlier file as it was."""
    partial = path.with_suffix('.partial')
    torch.save(state, partial)
    partial.replace(path)


def main():
    """Train one model."""
    args = parse_args()
    rank, device = setup()
    world_size = dist.get_world_size()
    assert args.batch_size % world_size == 0, 'the GPUs must share a batch equally'
    args.output.mkdir(parents=True, exist_ok=True)
    index = args.output / 'images.npz'
    if rank == 0 and not index.exists():
        index_images(args.data_path, index)
    dist.barrier()

    vae = load_autoencoder(args.vae, device)
    seed_all(args.seed)
    model = build_model(args.model, args.ffn).to(device)
    average = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    ddp_model = DistributedDataParallel(model, device_ids=[device], broadcast_buffers=False)
    diffusion = create_diffusion('')
    seed_all(args.seed + rank)

    step = 0
    latest = args.output / 'latest.pt'
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'])
        average.load_state_dict(state['ema'])
        optimizer.load_state_dict(state['optimizer'])
        set_rng_state(state['rng_by_rank'][rank], device)
        step = state['step']
        del state

    def log(**event):
        if rank == 0:
            line = json.dumps(event)
            print(line, flush=True)
            with open(args.output / 'train.jsonl', 'a') as f:
                f.write(f'{line}\n')

    log(
        event='start',
        step=step,
        world_size=world_size,
        **{k: str(v) for k, v in vars(args).items()},
    )
    dataset = ImageNet(args.data_path, index, args.seed)
    batches = training_batches(dataset, args.batch_size, rank, world_size, args.workers, step)
    model.train()
    total, count, start = 0.0, 0, time.monotonic()
    while step < args.steps:
        images, labels = (x.to(device, non_blocking=True) for x in next(batches))
        with torch.no_grad():
            latents = encode(vae, images, args.vae_batch)
        times = torch.randint(0, diffusion.num_timesteps, (len(images),), device=device)
        optimizer.zero_grad(set_to_none=True)
        losses = diffusion.training_losses(ddp_model, latents, times, model_kwargs={'y': labels})
        loss = losses['loss'].mean()
        loss.backward()
        optimizer.step()
        update_average(average, model, args.ema_decay)
        step += 1
        total, count = total + loss.item(), count + 1

        if step % args.log_every == 0 or step == args.steps:
            mean = sum(gather(total / count)) / world_size
            assert mean == mean, 'the loss is not a number'
            log(event='train', step=step, loss=mean, seconds=(time.monotonic() - start) / count)
            total, count, start = 0.0, 0, time.monotonic()
        if step % args.save_every == 0 or step == args.steps:
            states = gather(rng_state(device))
            if rank == 0:
                state = {
                    'model': model.state_dict(),
                    'ema': average.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'rng_by_rank': states,
                    'step': step,
                    'args': vars(args),
                }
                save(latest, state)
                if step % args.keep_every == 0 or step == args.steps:
                    kept = args.output / f'{step:07d}.pt'
                    kept.unlink(missing_ok=True)
                    os.link(latest, kept)
            dist.barrier()
    log(event='done', step=step)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()

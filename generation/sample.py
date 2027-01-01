r"""Sample images from a checkpoint of DiF, with one process per GPU.

    torchrun --nproc_per_node=4 sample.py --model DiF-S/2 --checkpoint runs/dif_s2/0400000.pt \
        --vae <sd-vae-ft-ema> --output samples/dif_s2

Writes <output>/samples.npz with the images (arr_0, [count, 256, 256, 3] in uint8) for metrics.py,
and their classes in <output>/labels.npy. The averaged weights are used. Number and seed of a
process decide about its images, so the same number of processes gives the same images.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from common import LATENT_SCALE, load_autoencoder, seed_all, setup
from dif import SIZES, build_model
from third_party.dit.diffusion import create_diffusion


def parse_args():
    """The options of the command line; the defaults are the settings of the paper."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add('--model', default='DiF-S/2', choices=SIZES)
    add('--ffn', default='gated', choices=['gated', 'plain'])
    add('--checkpoint', required=True)
    add('--vae', required=True, help='folder of the autoencoder')
    add('--output', required=True, type=Path)
    add('--count', type=int, default=50_000, help='number of images')
    add('--sampling-steps', type=int, default=250)
    add('--guidance', type=float, default=1.0, help='scale of the guidance; 1 turns it off')
    add('--batch-size', type=int, default=64, help='images per GPU')
    add('--vae-batch', type=int, default=8, help='images that the autoencoder takes at once')
    add('--seed', type=int, default=0)
    return parser.parse_args()


def guided(model, scale):
    """The model with classifier-free guidance, for `p_sample_loop`.

    The images are doubled only for the network, once with their class and once without one. The
    sampler keeps one state per image and draws the same noise as without guidance.
    """

    def forward(x, t, y):
        no_class = torch.full_like(y, 1000)
        double = (torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, no_class]))
        return model.forward_with_cfg(*double, scale)[: len(x)]

    return forward


def decode(vae, latents, batch):
    """Images of latents, [B, 4, 32, 32] -> [B, 256, 256, 3] in uint8."""
    parts = [vae.decode(part / LATENT_SCALE).sample for part in latents.split(batch)]
    pixels = torch.clamp(127.5 * torch.cat(parts) + 128.0, 0, 255)
    return pixels.permute(0, 2, 3, 1).to('cpu', dtype=torch.uint8).numpy()


def merge(output, world_size, count):
    """Join the files of the processes, whose images take turns, and delete them."""
    images = np.empty((count, 256, 256, 3), np.uint8)
    labels = np.empty(count, np.int64)
    for rank in range(world_size):
        own = len(labels[rank::world_size])
        images[rank::world_size] = np.load(output / f'images{rank}.npy', mmap_mode='r')[:own]
        labels[rank::world_size] = np.load(output / f'labels{rank}.npy')[:own]
    np.savez(output / 'samples.npz', arr_0=images)
    np.save(output / 'labels.npy', labels)
    for rank in range(world_size):
        (output / f'images{rank}.npy').unlink()
        (output / f'labels{rank}.npy').unlink()


@torch.no_grad()
def main():
    """Sample with one model."""
    args = parse_args()
    rank, device = setup()
    world_size = dist.get_world_size()
    seed_all(args.seed * world_size + rank)
    args.output.mkdir(parents=True, exist_ok=True)

    model = build_model(args.model, args.ffn)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(state['ema'])
    del state
    model = model.to(device).eval().requires_grad_(False)
    vae = load_autoencoder(args.vae, device)
    diffusion = create_diffusion(str(args.sampling_steps))
    forward = model if args.guidance == 1 else guided(model, args.guidance)
    seed_all(args.seed * world_size + rank)

    n = args.batch_size
    batches = math.ceil(args.count / (n * world_size))
    images = np.lib.format.open_memmap(
        args.output / f'images{rank}.npy', 'w+', np.uint8, (batches * n, 256, 256, 3)
    )
    labels = np.empty(batches * n, np.int64)
    for i in range(batches):
        noise = torch.randn(n, model.in_channels, 32, 32, device=device)
        y = torch.randint(0, 1000, (n,), device=device)
        latents = diffusion.p_sample_loop(
            forward,
            noise.shape,
            noise,
            clip_denoised=False,
            model_kwargs={'y': y},
            progress=False,
            device=device,
        )
        images[i * n : (i + 1) * n] = decode(vae, latents, args.vae_batch)
        labels[i * n : (i + 1) * n] = y.cpu().numpy()
        if rank == 0:
            print(f'batch {i + 1}/{batches}', flush=True)
    images.flush()
    np.save(args.output / f'labels{rank}.npy', labels)
    dist.barrier()
    if rank == 0:
        merge(args.output, world_size, args.count)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()

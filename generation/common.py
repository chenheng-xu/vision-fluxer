"""What training and sampling share: the process group, random states and the autoencoder."""

import os
import random

import numpy as np
import torch
import torch.distributed as dist

# Factor between the latents of the autoencoder and those of the diffusion model.
LATENT_SCALE = 0.18215


def setup():
    """Start the process group with deterministic FP32 arithmetic; returns rank and device."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    device = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    dist.init_process_group('nccl')
    return dist.get_rank(), device


def seed_all(seed):
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rng_state(device):
    """The random states of this process."""
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'cpu': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state(device),
    }


def set_rng_state(state, device):
    """Restore what `rng_state` returned."""
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state(state['cuda'], device)


def gather(value):
    """The values of all processes as a list."""
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def load_autoencoder(folder, device):
    """The Stable Diffusion autoencoder from a local folder, in FP32 and without gradients."""
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(folder, local_files_only=True, torch_dtype=torch.float32)
    return vae.eval().requires_grad_(False).to(device)

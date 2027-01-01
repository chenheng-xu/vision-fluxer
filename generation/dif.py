"""Diffusion Fluxer (DiF): DiT with the fluxer in place of self-attention.

The embeddings, the conditioning (adaLN-Zero), the norms and the last layer are those of DiT. The
fluxer and the gated FFN are those of ViF. Shapes: B images, N = H x W tokens, C channels.
"""

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from third_party.dit.models import DiT, modulate

sys.path.append(str(Path(__file__).resolve().parents[1] / 'classification'))
from models.vif import EARLIER_NAMES, Fluxer, GatedFFN, rename_earlier

SIZES = {
    'DiF-S/2': {'depth': 12, 'hidden_size': 384, 'num_heads': 6},
    'DiF-B/2': {'depth': 12, 'hidden_size': 768, 'num_heads': 12},
    'DiF-L/2': {'depth': 24, 'hidden_size': 1024, 'num_heads': 16},
    'DiF-XL/2': {'depth': 28, 'hidden_size': 1152, 'num_heads': 16},
}


def on_grid(layer, x):
    """Apply a layer over [B, H, W, C] to the tokens of a square image, [B, N, C] -> [B, N, C]."""
    side = math.isqrt(x.shape[1])
    return layer(x.reshape(x.shape[0], side, side, -1)).reshape(x.shape)


def init_weights(module):
    """Initialize a layer the way DiT does: Xavier weights and zero biases in the linear layers.

    The weights of the depthwise convolutions are stored channels last, like the gradients that
    cuDNN returns for them. DDP needs the same layout for both.
    """
    for part in module.modules():
        if isinstance(part, nn.Linear):
            nn.init.xavier_uniform_(part.weight)
            if part.bias is not None:
                nn.init.zeros_(part.bias)
        elif isinstance(part, nn.Conv2d):
            part.weight.data = part.weight.data.to(memory_format=torch.channels_last)
    return module


class FFN(nn.Module):
    """The plain FFN of DiT, made from its two linear layers, [..., C] -> [..., C]."""

    def __init__(self, proj_in, proj_out):
        super().__init__()
        self.proj_in = proj_in
        self.proj_out = proj_out

    def forward(self, x):
        return self.proj_out(F.gelu(self.proj_in(x), approximate='tanh'))


class DiFBlock(nn.Module):
    """Block of DiT with other layers inside, [B, N, C] and the condition [B, C] -> [B, N, C].

    The condition (time step and class) gives a shift, a scale and a gate for the mixer and for the
    FFN. The gates start at 0, so a new block passes the tokens on unchanged.
    """

    def __init__(self, block, mixer, ffn):
        super().__init__()
        self.norm1 = block.norm1
        self.mixer = mixer
        self.norm2 = block.norm2
        self.ffn = ffn
        self.adaLN_modulation = block.adaLN_modulation

    def forward(self, x, condition):
        modulation = self.adaLN_modulation(condition).chunk(6, dim=1)
        shift1, scale1, gate1, shift2, scale2, gate2 = modulation
        h = on_grid(self.mixer, modulate(self.norm1(x), shift1, scale1))
        x = x + gate1.unsqueeze(1) * h
        h = on_grid(self.ffn, modulate(self.norm2(x), shift2, scale2))
        return x + gate2.unsqueeze(1) * h


class DiF(DiT):
    """DiT whose blocks mix the tokens with the fluxer.

    `ffn` is 'gated' for the gated FFN of ViF or 'plain' for the FFN of DiT. The layers that are
    the same as in DiT get the same initial weights as a DiT with the same seed.
    """

    def __init__(self, ffn='gated', **kwargs):
        super().__init__(**kwargs)
        dim = self.pos_embed.shape[-1]
        mixers = [init_weights(Fluxer(dim)) for _ in self.blocks]
        if ffn == 'gated':
            ffns = [init_weights(GatedFFN(dim, 4 * dim)) for _ in self.blocks]
        elif ffn == 'plain':
            ffns = [FFN(block.mlp.fc1, block.mlp.fc2) for block in self.blocks]
        else:
            raise ValueError(f'unknown FFN: {ffn}')
        self.blocks = nn.ModuleList(
            DiFBlock(block, mixer, ffn) for block, mixer, ffn in zip(self.blocks, mixers, ffns)
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Read checkpoints with earlier names of the parts as well."""
        names = [(r'\.attn\.core\.', '.mixer.'), *EARLIER_NAMES]
        rename_earlier(state_dict, prefix, names)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def build_model(name, ffn='gated'):
    """A model for class-conditional ImageNet at 256 x 256, which is 32 x 32 in the latents."""
    return DiF(ffn=ffn, input_size=32, patch_size=2, num_classes=1000, **SIZES[name])

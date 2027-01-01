"""Vision Fluxer (ViF): a backbone of four stages whose token mixer is a dynamic global convolution.

Shapes: B images, H x W tokens, C channels of a stage, D channels inside the fluxer. Tokens are
[B, H, W, C] everywhere outside the convolutions.
"""

import os
import re
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, trunc_normal_
from torch.utils.checkpoint import checkpoint

from .layers import Downsampling, Stem

# Names that the parts had in earlier checkpoints, and their names now. Applied in this order.
EARLIER_NAMES = [
    (r'^patch_embed\.', 'embedding.'),
    (r'^layers\.', 'stages.'),
    (r'^outnorm(\d+)\.', r'out_norms.\1.'),
    (r'\.ln_([12])\.', r'.norm\1.'),
    (r'\.self_attention\.', '.mixer.'),
    (r'\.mixer\.in_proj\.', '.mixer.proj_in.'),
    (r'\.mixer\.lconv1\.', '.mixer.conv_q.'),
    (r'\.mixer\.lconv3\.', '.mixer.conv_v.'),
    (r'\.mixer\.x_norm\.', '.mixer.norm_q.'),
    (r'\.mixer\.c_norm\.', '.mixer.norm_k.'),
    (r'\.mixer\.out_norm\.', '.mixer.norm.'),
    (r'\.mixer\.out_proj\.', '.mixer.proj_out.'),
    (r'\.mixer\.skip_scale$', '.mixer.skip'),
    (r'\.mlp\.fc1\.', '.ffn.proj_in.'),
    (r'\.mlp\.dwconv\.', '.ffn.conv.'),
    (r'\.mlp\.fc2\.', '.ffn.proj_out.'),
]


def rename_earlier(state_dict, prefix, names):
    """Give the weights below `prefix` the names of today, following the pairs in `names`."""
    for name in [name for name in state_dict if name.startswith(prefix)]:
        now = name[len(prefix) :]
        for pattern, replacement in names:
            now = re.sub(pattern, replacement, now)
        if prefix + now != name:
            state_dict[prefix + now] = state_dict.pop(name)


def depthwise(dim):
    """Depthwise 3 x 3 convolution over [B, C, H, W]."""
    return nn.Conv2d(dim, dim, 3, padding=1, groups=dim)


def convolve_tokens(conv, x, channels_last=False):
    """Apply a convolution over [B, C, H, W] to tokens, [B, H, W, C] -> [B, H, W, C].

    With `channels_last` the convolution runs in the memory layout of the tokens.
    """
    x = x.permute(0, 3, 1, 2)
    return conv(x if channels_last else x.contiguous()).permute(0, 2, 3, 1)


class Fluxer(nn.Module):
    """Gated global convolution over the H x W tokens, [B, H, W, C] -> [B, H, W, C].

        q, k, v = W_in x
        q = LayerNorm(SiLU(conv(q)))    the signal
        k = LayerNorm(SiLU(k))          the kernel, as large as the signal and read from the input
        v = SiLU(conv(v))               the gate
        y = W_out LayerNorm((q * k + s . q) . v)

    The convolution `*` is circular in both directions and runs per channel. It is computed with
    orthonormal 2D FFTs in FP32, so it costs O(HW log HW).

    `skip` is the learned constant s per channel, added to the spectrum of the kernel:
    H = FFT(k) + s. With orthonormal transforms this is a delta at offset 0. s starts at 1.
    """

    def __init__(self, dim, expand_ratio=1.0):
        super().__init__()
        inner = int(expand_ratio * dim)
        self.proj_in = nn.Linear(dim, 3 * inner, bias=False)
        self.conv_q = depthwise(inner)
        self.conv_v = depthwise(inner)
        self.norm_q = nn.LayerNorm(inner)
        self.norm_k = nn.LayerNorm(inner)
        self.norm = nn.LayerNorm(inner)
        self.proj_out = nn.Linear(inner, dim, bias=False)
        self.skip = nn.Parameter(torch.ones(inner))

    def convolve(self, q, k):
        """Circular convolution of `q` with `k` plus the skip, [B, H, W, D] -> [B, H, W, D]."""
        size = q.shape[1:3]
        Q = torch.fft.rfft2(q.permute(0, 3, 1, 2).contiguous().float(), norm='ortho')
        K = torch.fft.rfft2(k.permute(0, 3, 1, 2).contiguous().float(), norm='ortho')
        y = torch.fft.irfft2(Q * (K + self.skip[:, None, None]), s=size, norm='ortho')
        return y.to(q.dtype).permute(0, 2, 3, 1).contiguous()

    def forward(self, x):
        q, k, v = self.proj_in(x).chunk(3, dim=-1)
        q = self.norm_q(F.silu(convolve_tokens(self.conv_q, q, channels_last=True)))
        k = self.norm_k(F.silu(k))
        v = F.silu(convolve_tokens(self.conv_v, v, channels_last=True))
        return self.proj_out(self.norm(self.convolve(q, k) * v))


class GatedFFN(nn.Module):
    """Gated feed-forward layer with a depthwise convolution, [B, H, W, C] -> [B, H, W, C].

    `hidden` is the width of a plain FFN. The gated one is 2 / 3 as wide, which gives the same
    number of parameters.
    """

    def __init__(self, dim, hidden):
        super().__init__()
        hidden = int(hidden * 2 / 3)
        self.proj_in = nn.Linear(dim, 2 * hidden)
        self.conv = depthwise(hidden)
        self.proj_out = nn.Linear(hidden, dim)

    def forward(self, x):
        gate, value = self.proj_in(x).chunk(2, dim=-1)
        return self.proj_out(F.gelu(convolve_tokens(self.conv, gate)) * value)


class ViFBlock(nn.Module):
    """Pre-norm residual block, [B, H, W, C] -> [B, H, W, C]: the fluxer, then the gated FFN.

    A depthwise convolution with its own residual before each of them encodes the positions (`cpe1`
    and `cpe2`, conditional positional encoding).
    """

    def __init__(self, dim, drop_path, ffn_ratio, expand_ratio):
        super().__init__()
        self.cpe1 = depthwise(dim)
        self.norm1 = nn.LayerNorm(dim)
        self.mixer = Fluxer(dim, expand_ratio)
        self.drop_path = DropPath(drop_path)
        self.cpe2 = depthwise(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = GatedFFN(dim, int(dim * ffn_ratio))

    def forward(self, x):
        x = x + convolve_tokens(self.cpe1, x)
        x = x + self.drop_path(self.mixer(self.norm1(x)))
        x = x + convolve_tokens(self.cpe2, x)
        return x + self.drop_path(self.ffn(self.norm2(x)))


class ViFStage(nn.Module):
    """The blocks of one resolution, [B, H, W, C] -> [B, H, W, C].

    `downsample` leads to the next stage and is called by the model, which may need the tokens
    before it. With `use_checkpoint` the blocks are computed again in the backward pass, which saves
    memory and leaves the gradient unchanged.
    """

    def __init__(self, dim, drop_paths, ffn_ratio, expand_ratio, downsample, use_checkpoint):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList(
            ViFBlock(dim, drop_path, ffn_ratio, expand_ratio) for drop_path in drop_paths
        )
        self.downsample = Downsampling(dim) if downsample else nn.Identity()

    def forward(self, x):
        for block in self.blocks:
            x = checkpoint(block, x, use_reentrant=True) if self.use_checkpoint else block(x)
        return x


class ViF(nn.Module):
    """Image classifier, [B, 3, 32H, 32W] -> [B, num_classes].

    `embed_dim` is the width of the first stage; every further stage has half the resolution and
    twice the width. `ffn_ratio` and `expand_ratio` (D / C) are one number, or one per stage.
    `drop_path_rate` is the rate of the last block, and the rate grows linearly from 0.
    """

    def __init__(
        self,
        in_channels=3,
        num_classes=1000,
        embed_dim=72,
        depths=(2, 4, 8, 4),
        ffn_ratio=(8.0, 8.0, 4.0, 4.0),
        expand_ratio=1.0,
        drop_rate=0.0,
        drop_path_rate=0.1,
        use_checkpoint=False,
    ):
        super().__init__()
        num_stages = len(depths)
        self.dims = [embed_dim * 2**i for i in range(num_stages)]
        ffn_ratios = self.per_stage(ffn_ratio, num_stages)
        expand_ratios = self.per_stage(expand_ratio, num_stages)
        drop_paths = iter(torch.linspace(0, drop_path_rate, sum(depths)).tolist())

        self.embedding = Stem(in_channels, embed_dim)
        self.dropout = nn.Dropout(drop_rate)
        self.stages = nn.ModuleList(
            ViFStage(
                self.dims[i],
                [next(drop_paths) for _ in range(depths[i])],
                ffn_ratios[i],
                expand_ratios[i],
                downsample=i < num_stages - 1,
                use_checkpoint=use_checkpoint,
            )
            for i in range(num_stages)
        )
        self.norm = nn.LayerNorm(self.dims[-1])
        self.head = nn.Linear(self.dims[-1], num_classes)
        self.apply(self.init_weights_of)

    @staticmethod
    def per_stage(value, num_stages):
        """One value per stage from a number or from a sequence of that length."""
        if not isinstance(value, (list, tuple)):
            return [value] * num_stages
        assert len(value) == num_stages, f'{value} must have one entry for each stage'
        return list(value)

    @staticmethod
    def init_weights_of(module):
        """Truncated normal weights and zero biases in the linear layers."""
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Read checkpoints with earlier names of the parts as well."""
        rename_earlier(state_dict, prefix, EARLIER_NAMES)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def stage_features(self, x):
        """The tokens that leave each stage, a list of [B, H_i, W_i, C_i]."""
        features = []
        x = self.dropout(self.embedding(x))
        for stage in self.stages:
            features.append(stage(x))
            x = stage.downsample(features[-1])
        return features

    def forward(self, x):
        x = self.norm(self.stage_features(x)[-1].flatten(1, 2))
        return self.head(x.transpose(1, 2).mean(-1))


class ViFBackbone(ViF):
    """ViF without its head, for detection and segmentation: [B, 3, H, W] -> 4 x [B, C_i, H_i, W_i].

    The tokens that leave each stage pass a LayerNorm of their own. `pretrained` is a checkpoint of
    the classifier and `key` the entry with its weights: `model`, or `model_ema` for the average.
    """

    def __init__(self, pretrained=None, key='model', **kwargs):
        super().__init__(**kwargs)
        del self.norm, self.head
        self.out_norms = nn.ModuleList(nn.LayerNorm(dim) for dim in self.dims)
        if pretrained:
            self.load_pretrained(pretrained, key)

    def load_pretrained(self, path, key):
        """Load the weights of the classifier.

        Without the file there is only a warning, so that a trained detector or segmentor can be
        tested without it.
        """
        if not os.path.isfile(path):
            warnings.warn(f'no file {path}: the backbone keeps its random weights', stacklevel=2)
            return
        weights = torch.load(path, map_location='cpu', weights_only=False)[key]
        missing, unexpected = self.load_state_dict(weights, strict=False)
        print(f'loaded {key} of {path}; missing {missing}, not used {unexpected}')

    def forward(self, x):
        return [
            norm(h).permute(0, 3, 1, 2).contiguous()
            for norm, h in zip(self.out_norms, self.stage_features(x))
        ]

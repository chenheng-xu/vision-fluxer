[← Vision Fluxer](../README.md)

# Models

`classification/models/vif.py` holds the operator and the backbone.

```text
Fluxer, [B, H, W, C] -> [B, H, W, C], with D = expand_ratio * C channels inside
  q, k, v = W_in x
  q = LayerNorm(SiLU(conv(q)))    the signal
  k = LayerNorm(SiLU(k))          the kernel
  v = SiLU(conv(v))               the gate
  y = W_out LayerNorm(iFFT(FFT(q) . (FFT(k) + s)) . v)
```

`conv` is a depthwise 3 x 3 convolution and `s` one learned constant per channel. The convolution is
circular in both directions and runs per channel.

A block applies the fluxer and then a gated FFN, both behind a LayerNorm and with a residual. A
depthwise convolution in front of each of them encodes the positions. A model is a convolutional
stem, four stages of blocks with a downsampling between them, and a linear head.

| Model | Width of the stages | Blocks | `expand_ratio` | Drop path | MESA | Parameters |
|---|---|---|---|---|---|---|
| ViF-Tiny | 72, 144, 288, 576 | 2, 4, 8, 4 | 1 | 0.2 | 1.0 | 29.6 M |
| ViF-Small | 84, 168, 336, 672 | 3, 5, 12, 5 | 1 | 0.3 | 1.5 | 51.8 M |
| ViF-Base | 96, 192, 384, 768 | 3, 5, 16, 5 | 2 | 0.5 | 2.0 | 97.0 M |

`generation/dif.py` holds DiF. The embeddings, the conditioning (adaLN-Zero) and the sizes are those
of DiT. `--ffn gated` uses the gated FFN of ViF and `--ffn plain` the FFN of DiT.

## Names of the parts

| Name | What it is |
|---|---|
| `embedding` | image -> tokens |
| `stages`, `blocks` | the four resolutions and their layers in order |
| `mixer` | the fluxer of a block, with `proj_in`, `conv_q`, `conv_v`, `norm_q`, `norm_k`, `skip` (s), `norm`, `proj_out` |
| `ffn` | the gated FFN, with `proj_in`, `conv`, `proj_out` |
| `norm1`, `norm2` | the norms in front of the mixer and of the FFN |
| `cpe1`, `cpe2` | the convolutions that encode the positions |
| `out_norms` | the norms of the four feature maps for detection and segmentation |
| `head` | the last linear map |

Checkpoints with earlier names of the parts load as well.

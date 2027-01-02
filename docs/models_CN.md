[← Vision Fluxer](../README_CN.md)

# 模型

算子和骨干网络在 `classification/models/vif.py`。

```text
Fluxer，[B, H, W, C] -> [B, H, W, C]，内部通道数 D = expand_ratio * C
  q, k, v = W_in x
  q = LayerNorm(SiLU(conv(q)))    信号
  k = LayerNorm(SiLU(k))          卷积核
  v = SiLU(conv(v))               门控
  y = W_out LayerNorm(iFFT(FFT(q) . (FFT(k) + s)) . v)
```

`conv` 是 3 x 3 深度卷积，`s` 是每个通道一个的可学习常数。卷积在两个方向上都是循环的，逐通道进行。

每个 block 依次是 fluxer 和门控 FFN，两者前面都有 LayerNorm，并带残差；每一个之前还有一个深度卷积编码位置。整个模型由卷积 stem、四个 stage（之间下采样）和一个线性分类头组成。

| 模型 | 各 stage 宽度 | block 数 | `expand_ratio` | Drop path | MESA | 参数量 |
|---|---|---|---|---|---|---|
| ViF-Tiny | 72, 144, 288, 576 | 2, 4, 8, 4 | 1 | 0.2 | 1.0 | 29.6 M |
| ViF-Small | 84, 168, 336, 672 | 3, 5, 12, 5 | 1 | 0.3 | 1.5 | 51.8 M |
| ViF-Base | 96, 192, 384, 768 | 3, 5, 16, 5 | 2 | 0.5 | 2.0 | 97.0 M |

DiF 在 `generation/dif.py`。嵌入、条件注入（adaLN-Zero）和尺寸与 DiT 相同。`--ffn gated` 用 ViF 的门控 FFN，`--ffn plain` 用 DiT 的 FFN。

## 各部分的名称

| 名称 | 含义 |
|---|---|
| `embedding` | 图像 -> token |
| `stages`、`blocks` | 四个分辨率，以及其中依次排列的层 |
| `mixer` | block 里的 fluxer，包含 `proj_in`、`conv_q`、`conv_v`、`norm_q`、`norm_k`、`skip`（即 s）、`norm`、`proj_out` |
| `ffn` | 门控 FFN，包含 `proj_in`、`conv`、`proj_out` |
| `norm1`、`norm2` | mixer 和 FFN 前面的归一化 |
| `cpe1`、`cpe2` | 编码位置的卷积 |
| `out_norms` | 检测和分割所用四张特征图的归一化 |
| `head` | 最后的线性层 |

用旧名称保存的权重也可以直接载入。

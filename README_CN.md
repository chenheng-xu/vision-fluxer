<div align="center">

<a href="https://chenheng-xu.github.io/vision-fluxer-project/"><img src="assets/banner.webp" width="100%" alt="Vision Fluxer：每张图像生成自己的全局卷积核。照片逐张变成训练好的 ViF-T 由它算出的卷积核。"></a>

<h2>Learning Dynamic Global Kernels for<br>Visual Recognition and Generation</h2>

Chenheng Xu &nbsp;·&nbsp; Dan Wu &nbsp;·&nbsp; Ying Nian Wu &nbsp;·&nbsp; Yixin Zhu

<sub>Peking University &nbsp;·&nbsp; University of California, Los Angeles</sub>

<p>
<a href="https://chenheng-xu.github.io/vision-fluxer-project/"><img src="https://img.shields.io/badge/Project-Page-b18cff?style=for-the-badge&labelColor=0d1117" alt="项目主页"></a>
<a href="https://chenheng-xu.github.io/vision-fluxer-project/#video"><img src="https://img.shields.io/badge/Video-2:15-b18cff?style=for-the-badge&labelColor=0d1117" alt="视频，2 分 15 秒"></a>
<img src="https://img.shields.io/badge/arXiv-soon-6e7681?style=for-the-badge&logo=arxiv&logoColor=white&labelColor=0d1117" alt="arXiv：即将上线">
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-b18cff?style=for-the-badge&labelColor=0d1117" alt="MIT 许可证"></a>
</p>

[English](README.md) &nbsp;|&nbsp; **中文**

**Vision Fluxer（ViF）是不用注意力的视觉骨干网络。**<br>
它的卷积核和特征图一样大，由每张图像自己生成。

</div>

<table>
<tr>
<td align="center" valign="top" width="33%"><h3>85.4 %</h3>ViF-B 在 ImageNet-1K 上的 top-1 准确率，计算量 17.9 G FLOPs</td>
<td align="center" valign="top" width="33%"><h3>51.5 AP &nbsp;·&nbsp; 52.0 mIoU</h3>ViF-B 在 COCO（Mask R-CNN）和 ADE20K（UPerNet）上的结果</td>
<td align="center" valign="top" width="33%"><h3>54 ×</h3>1024 × 1024 分辨率下，混合一步比 FlashAttention 快的倍数</td>
</tr>
</table>

<p align="center">
<a href="#思路">思路</a> &nbsp;•&nbsp;
<a href="#fluxer-层">Fluxer 层</a> &nbsp;•&nbsp;
<a href="#结果">结果</a> &nbsp;•&nbsp;
<a href="#快速开始">快速开始</a> &nbsp;•&nbsp;
<a href="#文档">文档</a> &nbsp;•&nbsp;
<a href="#引用">引用</a>
</p>

## 思路

注意力能看到整张图，也能随图像变化，但计算量随 token 数的平方增长。频域滤波能以很低的代价看到整张图，但对所有图像都用同一个滤波器。Vision Fluxer 在空间域为每张图像生成新的全局卷积核，再用 FFT 完成卷积。

<img src="assets/kernels.webp" width="100%" alt="六张照片和 ViF-T 为它们生成的卷积核。换成其他图像的卷积核后，准确率下降 12.3 个百分点。">

上面的卷积核来自训练好的 ViF-T，每一个都跟随自己图像的内容。把卷积核换成其他图像的，同一个模型的准确率会下降 12.3 个百分点。

## Fluxer 层

<img src="assets/layer.webp" width="100%" alt="fluxer 把特征图分成信号、卷积核和门控三路。信号和卷积核的频谱相乘，再由门控调制结果。">

**Fluxer** 把特征图投影成信号 $u$、卷积核 $c$ 和门控 $z$，三者都和特征图一样大。它以 $O(N \log N)$ 的复杂度用卷积核对信号做卷积，再乘上门控：

```math
\begin{aligned}
u, c, z &= W_{\mathrm{in}}\, x \\
y &= W_{\mathrm{out}}\, \mathrm{LayerNorm}\Big(\mathcal F^{-1}\big(\mathcal F(\hat u) \odot \mathcal F(\hat c)\big) \odot \hat z\Big)
\end{aligned}
```

带帽的符号表示各分支上的轻量处理：三路都有 SiLU，信号和门控还有 3 × 3 深度卷积，信号和卷积核还有 LayerNorm。

```python
import sys

import torch

sys.path.append('classification')
from models.vif import Fluxer, ViF

mixer = Fluxer(dim=64)
y = mixer(torch.randn(2, 56, 56, 64))  # [B, H, W, C] -> [B, H, W, C]，H 和 W 任意

model = ViF()  # ViF-T
logits = model(torch.randn(2, 3, 224, 224))  # [2, 1000]
```

## 结果

### 识别

| 骨干网络 | 参数量 | FLOPs | ImageNet-1K top-1 | COCO box AP | COCO mask AP | ADE20K mIoU |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| ViF-T | 29.6&nbsp;M | 5.7&nbsp;G | **83.9** | 49.2 | 43.9 | 49.8 |
| ViF-S | 51.8&nbsp;M | 10.0&nbsp;G | **84.8** | 50.3 | 44.6 | 51.4 |
| ViF-B | 97.0&nbsp;M | 17.9&nbsp;G | **85.4** | 51.5 | 45.5 | 52.0 |

<sub>COCO：Mask R-CNN，3× 训练周期。ADE20K：UPerNet，多尺度测试。</sub>

<p align="center"><img src="assets/imagenet.png" width="74%" alt="ImageNet-1K 准确率与 FLOPs 的关系。三个 ViF 模型都高于其他骨干网络。"></p>

### 生成

**Diffusion Fluxer（DiF）** 把 DiT 的自注意力换成 fluxer。同样训练 40 万步、引导系数 1.5 时，它在 ImageNet 256 × 256 类别条件生成上，每个尺寸的 FID 都更低：

| FID，越低越好 | S/2 | B/2 | L/2 |
|:--|:-:|:-:|:-:|
| DiT | 45.78 | 22.41 | 7.53 |
| DiF，DiT 的 FFN | 36.10 | 16.30 | 6.46 |
| DiF，门控 FFN | **34.02** | **14.51** | **5.67** |

<img src="assets/samples.webp" width="100%" alt="DiF-L/2 生成的 45 张图像。">

<p align="center"><sub>DiF-L/2 的生成样本，经过挑选，每类一张。</sub></p>

## 快速开始

```bash
git clone https://github.com/chenheng-xu/vision-fluxer.git && cd vision-fluxer
pip install -r requirements.txt
```

**分类**（ImageNet-1K）。训练中断后，用同一条命令接着跑：

```bash
cd classification
torchrun --nproc_per_node=8 main.py --cfg configs/vif/vif_tiny.yaml --data-path <ImageNet>
```

**检测和分割**，基于 MMDetection 和 MMSegmentation：

```bash
cd detection && bash tools/dist_train.sh configs/vif/mask_rcnn_vif_tiny_1x.py 8
cd ../segmentation && bash tools/dist_train.sh configs/vif/upernet_vif_tiny.py 8
```

**生成**，需要单独的环境：

```bash
cd generation
torchrun --nproc_per_node=4 train.py --model DiF-S/2 --data-path <ImageNet>/train \
    --vae <sd-vae-ft-mse> --output runs/dif_s2
```

测试、采样、数据目录和各任务的包版本见[训练文档](docs/training_CN.md)。

## 文档

- [**模型**](docs/models_CN.md)：算子、三个尺寸、DiF、各部分的名称
- [**训练**](docs/training_CN.md)：分类、检测、分割和生成的训练、测试与采样
- [**开发**](docs/development_CN.md)：测试、代码规范、第三方代码和许可证

```text
classification/  模型，以及 ImageNet-1K 分类
detection/       COCO 上的 Mask R-CNN 和 Cascade Mask R-CNN
segmentation/    ADE20K 上的 UPerNet
generation/      ImageNet 256 × 256 上的 DiF
scripts/         批量训练、计算量、表格和图片
tests/           python -m unittest discover tests
```

## 引用

```bibtex
@misc{xu2027learning,
  title  = {Learning Dynamic Global Kernels for Visual Recognition and Generation},
  author = {Xu, Chenheng and Wu, Dan and Wu, Ying Nian and Zhu, Yixin},
  year   = {2027},
  note   = {Preprint}
}
```

## 许可证和致谢

仓库使用 [MIT 许可证](LICENSE)。DiF 建立在 [DiT](https://github.com/facebookresearch/DiT) 的代码之上，其许可证（CC BY-NC 4.0）不允许商业用途。其他部分来自 [Swin Transformer](https://github.com/microsoft/Swin-Transformer)、[MLLA](https://github.com/LeapLabTHU/MLLA)、[MMDetection](https://github.com/open-mmlab/mmdetection)、[MMSegmentation](https://github.com/open-mmlab/mmsegmentation) 和 [ADM](https://github.com/openai/guided-diffusion)，各文件的许可证见[清单](docs/development_CN.md#第三方代码和许可证)。

另见 [**Time Fluxer**](https://github.com/chenheng-xu/time-fluxer)：同一思路用于高维时间序列预测。

# Vision Fluxer（ViF）

[English](README.md)

ViF 是一个视觉骨干网络。它的 token mixer（fluxer）是动态全局卷积：卷积核与特征图一样大，并且由输入算出。卷积用 FFT 计算，N 个 token 的复杂度是 O(N log N)。仓库包含 ImageNet 分类、COCO 检测、ADE20K 分割的代码，以及用于 ImageNet 类别条件生成的扩散模型 DiF。

| 文件夹 | 内容 |
|---|---|
| `classification/` | 模型，以及在 ImageNet 上的训练和测试 |
| `detection/` | COCO 上的 Mask R-CNN 和 Cascade Mask R-CNN，基于 MMDetection |
| `segmentation/` | ADE20K 上的 UPerNet，基于 MMSegmentation |
| `generation/` | DiF：把 DiT 的自注意力换成 fluxer |
| `scripts/` | 批量训练和测试检测、分割模型，统计计算量、汇总表格和画图 |
| `tests/` | 单元测试 |

## 模型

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

### 各部分的名称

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

## 安装

```bash
pip install -r requirements.txt
```

除分类所需的包以外，其他任务还需要哪些包，文件里有说明。

## 分类

`<ImageNet>` 下有 `train` 和 `val` 两个文件夹，其中每个类别一个文件夹。

```bash
cd classification
torchrun --nproc_per_node=8 main.py --cfg configs/vif/vif_tiny.yaml --data-path <ImageNet>
torchrun --nproc_per_node=8 main.py --cfg configs/vif/vif_tiny.yaml --data-path <ImageNet> \
    --pretrained outputs/tiny/best_ckpt_ema.pth --eval
```

- AdamW，权重衰减 0.05，共 300 个 epoch，前 20 个预热，之后按余弦下降。每步 1024 张图（8 张卡，每张 128）时峰值学习率为 1e-3，并随每步图像数等比例缩放。
- 训练过了四分之一之后，损失加上 MESA 项，即与权重滑动平均模型的预测之间的交叉熵。
- `outputs/<模型>` 保存最新的权重，以及模型和滑动平均各自最好的权重。训练中断后，用同一条命令接着跑。`--tag` 用来区分同一个模型的多次训练。
- 全部选项见 `classification/config.py`，用 `--opts KEY VALUE ...` 可以设置任意一项。

单独使用骨干网络：

```python
import sys

sys.path.append('classification')
from models.vif import ViFBackbone

backbone = ViFBackbone(
    pretrained='classification/outputs/tiny/best_ckpt_ema.pth', key='model_ema', embed_dim=72
)
maps = backbone(images)  # [B, 3, H, W] -> 步长为 4、8、16、32 的四张特征图
```

## 检测和分割

配置从 `detection/data/coco` 和 `segmentation/data/ade/ADEChallengeData2016` 读取数据（目录结构与 OpenMMLab 相同），从 `classification/outputs/<模型>/best_ckpt_ema.pth` 读取骨干网络的权重。

```bash
cd detection
bash tools/dist_train.sh configs/vif/mask_rcnn_vif_tiny_1x.py 8
bash tools/dist_test.sh configs/vif/mask_rcnn_vif_tiny_1x.py <checkpoint> 8

cd ../segmentation
bash tools/dist_train.sh configs/vif/upernet_vif_tiny.py 8
bash tools/dist_test.sh configs/vif/upernet_vif_tiny.py <checkpoint> 8          # 单尺度
bash tools/dist_test.sh configs/vif/upernet_vif_tiny.py <checkpoint> 8 --tta    # 多尺度
```

| 配置 | 任务 |
|---|---|
| `mask_rcnn_vif_<size>_<1x\|3x>.py` | Mask R-CNN，12 或 36 个 epoch |
| `cascade_mask_rcnn_vif_<size>_<1x\|3x>.py` | Cascade Mask R-CNN，12 或 36 个 epoch |
| `upernet_vif_<size>.py` | UPerNet，30 万次迭代 |

所有配置每步 16 张图，即 8 张卡、每张 2 张图。批量运行的脚本：

```bash
scripts/downstream.sh detection                      # 训练并测试全部配置，最后打印表格
python scripts/collect.py detection/work_dirs        # 只打印表格
python scripts/complexity.py detection/configs/vif/mask_rcnn_vif_tiny_1x.py
python scripts/visualize.py detection/configs/vif/mask_rcnn_vif_tiny_1x.py <checkpoint> --images 139
```

FLOPs 统计了卷积、线性层和归一化，不含 FFT 和两个张量的逐元素乘积，因为统计工具没有这两类运算的规则。

## 生成

自编码器用 `stabilityai/sd-vae-ft-mse`（训练）和 `stabilityai/sd-vae-ft-ema`（采样），都从本地文件夹读取。

```bash
cd generation
torchrun --nproc_per_node=4 train.py --model DiF-S/2 --data-path <ImageNet>/train \
    --vae <sd-vae-ft-mse> --output runs/dif_s2
torchrun --nproc_per_node=4 sample.py --model DiF-S/2 --checkpoint runs/dif_s2/0400000.pt \
    --vae <sd-vae-ft-ema> --output samples/dif_s2 --guidance 1.5
python metrics.py <VIRTUAL_imagenet256_labeled.npz> samples/dif_s2/samples.npz \
    --inception <classify_image_graph_def.pb>
```

- 共 40 万步，每步 256 张图；AdamW，学习率 1e-4，无权重衰减；滑动平均系数 0.9999；FP32。图像在训练过程中实时编码。
- 训练从 `latest.pt` 接着跑。GPU 数量不变时，续训的批次和噪声与不中断时相同。
- 用滑动平均权重采样 50,000 张图，250 步。`--guidance` 默认为 1，即不用引导。
- FID、sFID、Inception score、precision 和 recall 由 ADM 的代码计算，需要 TensorFlow。[参考数据和 Inception 模型](https://github.com/openai/guided-diffusion/tree/main/evaluations)在 ADM 的页面上。

## 测试

```bash
python -m unittest discover tests       # CPU，约一分钟
```

没有安装 MMDetection 和 MMSegmentation 时，会跳过配置的测试。

## 代码规范

规则写在 `pyproject.toml`，对应 ruff 0.15.20：

```bash
ruff format .
ruff check .
shellcheck scripts/*.sh
```

- 每行最多 100 个字符，字符串用单引号，import 按顺序排列。
- 每个模块、类和函数都有 docstring，第一句单独成行；测试的名称直接说明检查什么。形状写成 `[B, H, W, C] -> [B, H, W, C]`。
- 代码上方的注释写成完整句子，行尾注释是小写短语。
- 代码和注释只说明做什么、为什么。日期、结果和决定写在 commit 信息里。
- 脚本开头说明用途和调用方法。

## 第三方代码和许可证

仓库使用 MIT 许可证。下列部分来自其他项目：

| 文件 | 来源 | 许可证 |
|---|---|---|
| `classification/main.py`、`config.py`、`data/`、`utils/` | 改自 [Swin Transformer](https://github.com/microsoft/Swin-Transformer) | MIT |
| `classification/models/layers.py` | 改自 [MLLA](https://github.com/LeapLabTHU/MLLA) | MIT |
| `detection/tools/`、`detection/configs/`（`vif/` 除外） | [MMDetection](https://github.com/open-mmlab/mmdetection) | Apache 2.0 |
| `segmentation/tools/`、`segmentation/configs/`（`vif/` 除外） | [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) | Apache 2.0 |
| `generation/third_party/dit/` | [DiT](https://github.com/facebookresearch/DiT) | CC BY-NC 4.0 |
| `generation/third_party/adm/` | [ADM](https://github.com/openai/guided-diffusion) | MIT |

DiF 建立在 DiT 的代码之上，该许可证不允许商业用途。

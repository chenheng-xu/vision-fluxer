[← Vision Fluxer](../README_CN.md)

# 训练和评测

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

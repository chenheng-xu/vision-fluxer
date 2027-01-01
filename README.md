# Vision Fluxer (ViF)

[中文](README_CN.md)

A vision backbone whose token mixer, the fluxer, is a dynamic global convolution: the kernel is as
large as the feature map and is read from the input. It is computed with FFTs in O(N log N) for N
tokens. The repository has the code for classification on ImageNet, detection on COCO, segmentation
on ADE20K, and the diffusion model DiF for class-conditional generation on ImageNet.

| Folder | Content |
|---|---|
| `classification/` | the models, and their training and test on ImageNet |
| `detection/` | Mask R-CNN and Cascade Mask R-CNN on COCO, with MMDetection |
| `segmentation/` | UPerNet on ADE20K, with MMSegmentation |
| `generation/` | DiF: DiT with the fluxer in place of self-attention |
| `scripts/` | many detectors or segmentors in a row, their cost, tables and pictures |
| `tests/` | unit tests |

## Models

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

### Names of the parts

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

## Installation

```bash
pip install -r requirements.txt
```

The file says which packages a task needs on top of those for classification.

## Classification

`<ImageNet>` has the folders `train` and `val` with one folder per class.

```bash
cd classification
torchrun --nproc_per_node=8 main.py --cfg configs/vif/vif_tiny.yaml --data-path <ImageNet>
torchrun --nproc_per_node=8 main.py --cfg configs/vif/vif_tiny.yaml --data-path <ImageNet> \
    --pretrained outputs/tiny/best_ckpt_ema.pth --eval
```

- AdamW with weight decay 0.05 for 300 epochs, 20 of them warmup, then cosine. The peak rate is 1e-3
  for 1024 images per step (128 on each of 8 GPUs) and is scaled with that number.
- After a quarter of the epochs the loss gets the MESA term, the cross-entropy with the predictions
  of the moving average of the weights.
- `outputs/<model>` gets the newest checkpoint and the best ones of the model and of its moving
  average. The same command goes on with a run that was stopped. `--tag` keeps several runs of one
  model apart.
- `classification/config.py` lists all options. `--opts KEY VALUE ...` sets any of them.

The backbone alone:

```python
import sys

sys.path.append('classification')
from models.vif import ViFBackbone

backbone = ViFBackbone(
    pretrained='classification/outputs/tiny/best_ckpt_ema.pth', key='model_ema', embed_dim=72
)
maps = backbone(images)  # [B, 3, H, W] -> four maps with strides 4, 8, 16 and 32
```

## Detection and segmentation

The configs read the data from `detection/data/coco` and `segmentation/data/ade/ADEChallengeData2016`
in the layout of OpenMMLab, and the weights of the backbone from
`classification/outputs/<model>/best_ckpt_ema.pth`.

```bash
cd detection
bash tools/dist_train.sh configs/vif/mask_rcnn_vif_tiny_1x.py 8
bash tools/dist_test.sh configs/vif/mask_rcnn_vif_tiny_1x.py <checkpoint> 8

cd ../segmentation
bash tools/dist_train.sh configs/vif/upernet_vif_tiny.py 8
bash tools/dist_test.sh configs/vif/upernet_vif_tiny.py <checkpoint> 8          # one scale
bash tools/dist_test.sh configs/vif/upernet_vif_tiny.py <checkpoint> 8 --tta    # many scales
```

| Config | Task |
|---|---|
| `mask_rcnn_vif_<size>_<1x\|3x>.py` | Mask R-CNN, 12 or 36 epochs |
| `cascade_mask_rcnn_vif_<size>_<1x\|3x>.py` | Cascade Mask R-CNN, 12 or 36 epochs |
| `upernet_vif_<size>.py` | UPerNet, 300k iterations |

All configs use 16 images per step, two on each of 8 GPUs. Scripts for many runs:

```bash
scripts/downstream.sh detection                      # train and test all, then print the table
python scripts/collect.py detection/work_dirs        # the table alone
python scripts/complexity.py detection/configs/vif/mask_rcnn_vif_tiny_1x.py
python scripts/visualize.py detection/configs/vif/mask_rcnn_vif_tiny_1x.py <checkpoint> --images 139
```

The FLOPs count convolutions, linear layers and norms. They leave out the FFTs and the products of
two tensors, for which the counters have no rule.

## Generation

The autoencoders are `stabilityai/sd-vae-ft-mse` (training) and `stabilityai/sd-vae-ft-ema`
(sampling), as local folders.

```bash
cd generation
torchrun --nproc_per_node=4 train.py --model DiF-S/2 --data-path <ImageNet>/train \
    --vae <sd-vae-ft-mse> --output runs/dif_s2
torchrun --nproc_per_node=4 sample.py --model DiF-S/2 --checkpoint runs/dif_s2/0400000.pt \
    --vae <sd-vae-ft-ema> --output samples/dif_s2 --guidance 1.5
python metrics.py <VIRTUAL_imagenet256_labeled.npz> samples/dif_s2/samples.npz \
    --inception <classify_image_graph_def.pb>
```

- 400k steps with 256 images each, AdamW with rate 1e-4 and without weight decay, moving average
  0.9999, FP32. The images are encoded during the training.
- Training goes on from `latest.pt` with the same batches and the same noise as without the stop, if
  the number of GPUs is the same.
- 50,000 samples with 250 steps and the averaged weights. `--guidance 1`, the default, samples
  without guidance.
- FID, sFID, Inception score, precision and recall come from the code of ADM, which needs TensorFlow.
  Its page has the [reference and the Inception graph](https://github.com/openai/guided-diffusion/tree/main/evaluations).

## Tests

```bash
python -m unittest discover tests       # CPU, about a minute
```

The tests of the configs are skipped without MMDetection and MMSegmentation.

## Code style

`pyproject.toml` holds the rules, for ruff 0.15.20:

```bash
ruff format .
ruff check .
shellcheck scripts/*.sh
```

- Lines have at most 100 characters and strings single quotes. Imports are sorted.
- Every module, class and function has a docstring that starts with one sentence on a line of its
  own; in tests the names say what they check. Shapes are written as `[B, H, W, C] -> [B, H, W, C]`.
- Comments above the code are sentences. Comments at the end of a line are short notes in lower
  case.
- Code and comments say what is done and why. Dates, results and decisions belong in the commit
  message.
- Scripts begin with what they do and how to call them.

## Code of others and licenses

The repository has the MIT license. These parts come from other projects:

| Files | Source | License |
|---|---|---|
| `classification/main.py`, `config.py`, `data/`, `utils/` | adapted from [Swin Transformer](https://github.com/microsoft/Swin-Transformer) | MIT |
| `classification/models/layers.py` | adapted from [MLLA](https://github.com/LeapLabTHU/MLLA) | MIT |
| `detection/tools/`, `detection/configs/` except `vif/` | [MMDetection](https://github.com/open-mmlab/mmdetection) | Apache 2.0 |
| `segmentation/tools/`, `segmentation/configs/` except `vif/` | [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) | Apache 2.0 |
| `generation/third_party/dit/` | [DiT](https://github.com/facebookresearch/DiT) | CC BY-NC 4.0 |
| `generation/third_party/adm/` | [ADM](https://github.com/openai/guided-diffusion) | MIT |

DiF builds on the code of DiT, whose license allows no commercial use.

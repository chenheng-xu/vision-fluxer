[← Vision Fluxer](../README.md)

# Training and evaluation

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

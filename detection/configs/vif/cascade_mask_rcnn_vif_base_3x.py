"""Cascade Mask R-CNN with ViF-Base on COCO, 3x schedule."""

_base_ = ['./cascade_mask_rcnn_3x.py']

model = dict(
    backbone=dict(
        _delete_=True,
        type='ViF',
        pretrained='../classification/outputs/base/best_ckpt_ema.pth',
        key='model_ema',
        embed_dim=96,
        depths=(3, 5, 16, 5),
        ffn_ratio=(8.0, 8.0, 4.0, 4.0),
        expand_ratio=2.0,
        drop_path_rate=0.5,
        use_checkpoint=True,
    ),
    neck=dict(in_channels=[96, 192, 384, 768]),
)

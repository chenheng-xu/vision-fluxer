"""Cascade Mask R-CNN with ViF-Tiny on COCO, 3x schedule."""

_base_ = ['./cascade_mask_rcnn_3x.py']

model = dict(
    backbone=dict(
        _delete_=True,
        type='ViF',
        pretrained='../classification/outputs/tiny/best_ckpt_ema.pth',
        key='model_ema',
        embed_dim=72,
        depths=(2, 4, 8, 4),
        ffn_ratio=(8.0, 8.0, 4.0, 4.0),
        expand_ratio=1.0,
        drop_path_rate=0.2,
        use_checkpoint=True,
    ),
    neck=dict(in_channels=[72, 144, 288, 576]),
)

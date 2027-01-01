"""Cascade Mask R-CNN with ViF-Small on COCO, 3x schedule."""

_base_ = ['./cascade_mask_rcnn_3x.py']

model = dict(
    backbone=dict(
        _delete_=True,
        type='ViF',
        pretrained='../classification/outputs/small/best_ckpt_ema.pth',
        key='model_ema',
        embed_dim=84,
        depths=(3, 5, 12, 5),
        ffn_ratio=(8.0, 8.0, 4.0, 4.0),
        expand_ratio=1.0,
        drop_path_rate=0.3,
        use_checkpoint=True,
    ),
    neck=dict(in_channels=[84, 168, 336, 672]),
)

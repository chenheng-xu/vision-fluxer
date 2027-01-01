"""UPerNet with ViF-Tiny on ADE20K."""

_base_ = ['./upernet.py']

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
        use_checkpoint=False,
    ),
    decode_head=dict(in_channels=[72, 144, 288, 576], num_classes=150),
    auxiliary_head=dict(in_channels=288, num_classes=150),
)

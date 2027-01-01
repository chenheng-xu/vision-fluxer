"""UPerNet with ViF-Base on ADE20K."""

_base_ = ['./upernet.py']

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
    decode_head=dict(in_channels=[96, 192, 384, 768], num_classes=150),
    auxiliary_head=dict(in_channels=384, num_classes=150),
)

optim_wrapper = dict(optimizer=dict(lr=3e-5))

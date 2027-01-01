"""Settings of Mask R-CNN with ViF, 3x schedule (36 epochs)."""

_base_ = ['../swin/mask-rcnn_swin-t-p4-w7_fpn_ms-crop-3x_coco.py']

# Weight decay of the norms: none, except for the two norms in front of the mixer and the FFN.
optim_wrapper = dict(
    paramwise_cfg=dict(custom_keys={'norm1': dict(decay_mult=1.0), 'norm2': dict(decay_mult=1.0)})
)

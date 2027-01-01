"""Parameters and FLOPs of a detector or segmentor.

    python scripts/complexity.py detection/configs/vif/mask_rcnn_vif_tiny_1x.py

The image has 800 x 1280 pixels for detection and 512 x 2048 for segmentation. The FLOPs follow
MMEngine, which counts convolutions, linear layers and norms but no FFTs. An auxiliary head is used
in training alone and is left out of the FLOPs.
"""

import argparse
import os
import sys
from functools import partial
from pathlib import Path

import torch
from mmengine.analysis import get_model_complexity_info
from mmengine.config import Config
from mmengine.model import revert_sync_batchnorm
from mmengine.registry import MODELS, init_default_scope
from mmengine.runner import Runner


def limit_mask_boxes(head, count):
    """Let the mask heads of Cascade Mask R-CNN see `count` boxes.

    Testing keeps this many boxes, and the forward pass of Mask R-CNN takes them too. The one of
    Cascade Mask R-CNN would give all 1000 proposals to its mask heads.
    """
    from mmdet.structures.bbox import bbox2roi

    def forward(x, proposals, data_samples):
        boxes = [proposal.bboxes for proposal in proposals]
        metas = [sample.metainfo for sample in data_samples]
        numbers = tuple(len(b) for b in boxes)
        rois, scores, deltas = head._refine_roi(x, bbox2roi(boxes), metas, numbers)
        rois = torch.cat(rois)[:count]
        masks = [head._mask_forward(i, x, rois)['mask_preds'] for i in range(head.num_stages)]
        return scores, deltas, masks

    head.forward = forward


def main():
    """Print the numbers for one config."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('config', type=Path)
    parser.add_argument('--size', type=int, nargs=2, help='height and width of the image')
    args = parser.parse_args()

    # The configs have paths relative to detection/ or segmentation/, whose model.py knows ViF.
    path = args.config.resolve()
    os.chdir(path.parents[2])
    sys.path.insert(0, str(path.parents[2]))
    import model  # noqa: F401

    config = Config.fromfile(path)
    init_default_scope(config.default_scope)
    segmentation = config.default_scope == 'mmseg'
    size = args.size or ((512, 2048) if segmentation else (800, 1280))
    config.model.backbone.pretrained = None
    config.model.backbone.use_checkpoint = False
    net = revert_sync_batchnorm(MODELS.build(config.model)).eval()
    if torch.cuda.is_available():
        net = net.cuda()
    print(f'number of params: {sum(p.numel() for p in net.parameters() if p.requires_grad)}')

    if segmentation:
        net.auxiliary_head = None
    elif type(net.roi_head).__name__ == 'CascadeRoIHead':
        limit_mask_boxes(net.roi_head, net.test_cfg.rcnn.max_per_img)
    # The heads also need the description of an image, here of the first one for validation.
    options = dict(config.val_dataloader, num_workers=0, persistent_workers=False)
    batch = net.data_preprocessor(next(iter(Runner.build_dataloader(options))))
    net.forward = partial(net.forward, data_samples=batch['data_samples'])
    result = get_model_complexity_info(net, (3, *size), show_table=False, show_arch=False)
    print(f'number of GFLOPs: {result["flops"] / 1e9:.2f}')


if __name__ == '__main__':
    main()

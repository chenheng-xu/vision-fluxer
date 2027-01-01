r"""Draw images next to their annotation and the prediction of a detector or segmentor.

    python scripts/visualize.py detection/configs/vif/mask_rcnn_vif_base_1x.py \
        detection/work_dirs/mask_rcnn_vif_base_1x/best_coco_bbox_mAP_epoch_12.pth \
        --images 139 1000 --output pictures

`--images` takes the numbers in the names of the validation images. Each of them gives
<output>/<number>.pdf and .png with three pictures: image, annotation, prediction.
"""

import argparse
import os
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mmcv
from mmengine.config import Config
from mmengine.registry import DATASETS, VISUALIZERS, init_default_scope


def annotations(config, segmentation):
    """The validation set with its annotations at the full size of the images."""
    if segmentation:
        load = [
            dict(type='LoadAnnotations', reduce_zero_label=True),
            dict(type='PackSegInputs'),
        ]
    else:
        load = [
            dict(type='LoadAnnotations', with_bbox=True, with_mask=True, box_type=None),
            dict(type='PackDetInputs'),
        ]
    dataset = config.val_dataloader.dataset
    dataset.pipeline = [dict(type='LoadImageFromFile'), *load]
    return DATASETS.build(dataset)


def main():
    """Draw the chosen images."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('config', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--images', type=int, nargs='+', required=True)
    parser.add_argument('--output', type=Path, default=Path('pictures'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threshold', type=float, default=0.5, help='lowest score of a box')
    args = parser.parse_args()
    path, checkpoint, output = (p.resolve() for p in (args.config, args.checkpoint, args.output))
    output.mkdir(parents=True, exist_ok=True)

    # The configs have paths relative to detection/ or segmentation/, whose model.py knows ViF.
    os.chdir(path.parents[2])
    sys.path.insert(0, str(path.parents[2]))
    import model  # noqa: F401

    config = Config.fromfile(path)
    config.model.backbone.pretrained = None
    init_default_scope(config.default_scope)
    segmentation = config.default_scope == 'mmseg'
    if segmentation:
        from mmseg.apis import inference_model as predict
        from mmseg.apis import init_model as load

        visualizer = VISUALIZERS.build(
            dict(type='SegLocalVisualizer', name='segmentation', alpha=0.5)
        )
        options = {}
    else:
        from mmdet.apis import inference_detector as predict
        from mmdet.apis import init_detector as load

        visualizer = VISUALIZERS.build(dict(type='DetLocalVisualizer', name='detection'))
        options = {'pred_score_thr': args.threshold}
    net = load(config, str(checkpoint), device=args.device)
    visualizer.dataset_meta = net.dataset_meta
    dataset = annotations(config, segmentation)
    places = {}
    for i in range(len(dataset)):
        name = Path(dataset.get_data_info(i)['img_path']).stem
        places[int(re.search(r'\d+$', name).group())] = i

    def draw(image, sample, truth):
        visualizer.add_datasample('', image, sample, draw_gt=truth, draw_pred=not truth, **options)
        return visualizer.get_image()

    for number in args.images:
        sample = dataset[places[number]]['data_samples']
        image = mmcv.imread(sample.img_path, channel_order='rgb')
        prediction = predict(net, sample.img_path)
        pictures = [image, draw(image, sample, True), draw(image, prediction, False)]
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))
        for ax, picture in zip(axes, pictures):
            ax.imshow(picture)
            ax.axis('off')
        fig.subplots_adjust(0, 0, 1, 1, wspace=0.015)
        for suffix in ('pdf', 'png'):
            file = output / f'{number}.{suffix}'
            fig.savefig(file, dpi=200, bbox_inches='tight', pad_inches=0.01)
        plt.close(fig)
        print(f'{number} done')


if __name__ == '__main__':
    main()

"""Turn the logs of scripts/downstream.sh into tables.

    python scripts/collect.py detection/work_dirs
    python scripts/collect.py segmentation/work_dirs

Prints one Markdown table per task. Parameters are in millions and FLOPs in billions, and the
metrics are in percent. A dash stands for a value that is not in the logs.
"""

import argparse
import re
from pathlib import Path

HEADS = {'mask_rcnn': 'Mask R-CNN', 'cascade_mask_rcnn': 'Cascade Mask R-CNN'}
SIZES = ['tiny', 'small', 'base']
DETECTION = ['bbox_mAP', 'bbox_mAP_50', 'bbox_mAP_75', 'segm_mAP', 'segm_mAP_50', 'segm_mAP_75']


def last(path, name, scale=1.0):
    """The last value behind `name:` in a log, times `scale`, as text."""
    text = path.read_text(errors='ignore') if path.is_file() else ''
    values = re.findall(rf'{re.escape(name)}:\s*([\d.]+)', text)
    return f'{float(values[-1]) * scale:.2f}' if values else '-'


def complexity(folder):
    """Parameters and FLOPs of a run."""
    log = folder / 'complexity.log'
    return [last(log, 'number of params', 1e-6), last(log, 'number of GFLOPs')]


def table(header, rows):
    """Print a Markdown table."""
    for row in [header, ['---'] * len(header), *rows]:
        print(f'| {" | ".join(row)} |')
    print()


def main():
    """Print the tables of one folder with runs."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('runs', type=Path, help='folder with one folder per run')
    args = parser.parse_args()

    detectors, segmentors = [], []
    for folder in args.runs.glob('*_vif_*'):
        head, _, rest = folder.name.partition('_vif_')
        size, _, schedule = rest.partition('_')
        if size not in SIZES:
            continue
        order = (head != 'mask_rcnn', schedule, SIZES.index(size))
        model = f'ViF-{size.capitalize()}'
        if head in HEADS:
            metrics = [last(folder / 'test.log', f'coco/{name}', 100) for name in DETECTION]
            row = [HEADS[head], model, schedule, *complexity(folder), *metrics]
            detectors.append((order, row))
        elif head == 'upernet':
            metrics = [last(folder / name, 'mIoU') for name in ('test.log', 'test_ms.log')]
            segmentors.append((order, [model, *complexity(folder), *metrics]))

    cost = ['Params (M)', 'FLOPs (G)']
    if detectors:
        metrics = ['AP box', 'AP50 box', 'AP75 box', 'AP mask', 'AP50 mask', 'AP75 mask']
        rows = [row for _, row in sorted(detectors)]
        table(['Head', 'Backbone', 'Schedule', *cost, *metrics], rows)
    if segmentors:
        rows = [row for _, row in sorted(segmentors)]
        table(['Backbone', *cost, 'mIoU, one scale', 'mIoU, many scales'], rows)


if __name__ == '__main__':
    main()

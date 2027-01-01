r"""FID, sFID, Inception score, precision and recall of sampled images, computed by ADM's code.

    python metrics.py <VIRTUAL_imagenet256_labeled.npz> <samples.npz> \
        --inception <classify_image_graph_def.pb> --output metrics.json

Needs TensorFlow with a GPU. The reference and the Inception graph are those of ADM:
https://github.com/openai/guided-diffusion/tree/main/evaluations
"""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

# ADM's code uses a name that NumPy has removed.
np.__dict__.setdefault('bool', np.bool_)
from third_party.adm import evaluator as adm  # noqa: E402


def main():
    """Compare the samples with the reference."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('reference', help='npz file with statistics and images of ImageNet')
    parser.add_argument('samples', help='npz file of sample.py')
    parser.add_argument('--inception', required=True, help='graph of the Inception network')
    parser.add_argument('--output', type=Path, help='json file for the metrics')
    args = parser.parse_args()

    adm.INCEPTION_V3_PATH = args.inception
    tf1 = tf.compat.v1
    tf1.disable_eager_execution()
    tf.config.experimental.enable_tensor_float_32_execution(False)
    options = tf1.ConfigProto(allow_soft_placement=True)
    options.gpu_options.allow_growth = True
    evaluator = adm.Evaluator(tf1.Session(config=options))

    reference = evaluator.read_activations(args.reference)
    samples = evaluator.read_activations(args.samples)
    fid_reference, sfid_reference = evaluator.read_statistics(args.reference, reference)
    fid_samples, sfid_samples = evaluator.read_statistics(args.samples, samples)
    precision, recall = evaluator.compute_prec_recall(reference[0], samples[0])
    metrics = {
        'FID': fid_samples.frechet_distance(fid_reference),
        'sFID': sfid_samples.frechet_distance(sfid_reference),
        'IS': evaluator.compute_inception_score(samples[0]),
        'Precision': precision,
        'Recall': recall,
    }
    text = json.dumps({name: float(value) for name, value in metrics.items()}, indent=2)
    print(text)
    if args.output:
        args.output.write_text(f'{text}\n')


if __name__ == '__main__':
    main()

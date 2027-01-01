"""Tests of DiF, of the order of its data and of its guidance, on the CPU."""

import inspect
import itertools
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from timm.models.vision_transformer import PatchEmbed

if 'bias' not in inspect.signature(PatchEmbed).parameters:
    raise unittest.SkipTest('the code of DiT needs timm 0.9')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'generation'))
from data import ImageNet, index_images, training_batches  # noqa: E402
from dif import DiF  # noqa: E402
from sample import guided, merge  # noqa: E402

SMALL = {'depth': 2, 'hidden_size': 48, 'num_heads': 4, 'input_size': 8, 'patch_size': 2}


def awake(model):
    """Give the layers that start at 0 random weights, so that the output is not 0."""
    for p in model.parameters():
        if not p.any():
            torch.nn.init.normal_(p, std=0.02)
    return model.eval()


class TestDiF(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(3, 4, 8, 8)
        self.t = torch.tensor([1, 500, 999])
        self.y = torch.tensor([0, 7, 999])

    def test_starts_at_zero(self):
        for ffn in ('gated', 'plain'):
            output = DiF(ffn=ffn, **SMALL).eval()(self.x, self.t, self.y)
            self.assertEqual(tuple(output.shape), (3, 8, 8, 8))
            self.assertFalse(output.any())

    def test_checkpoints_with_earlier_names_load(self):
        for ffn in ('gated', 'plain'):
            model, other = awake(DiF(ffn=ffn, **SMALL)), DiF(ffn=ffn, **SMALL).eval()
            earlier = {}
            for name, value in model.state_dict().items():
                for now, before in [
                    ('.mixer.proj_in.', '.attn.core.in_proj.'),
                    ('.mixer.conv_q.', '.attn.core.lconv1.'),
                    ('.mixer.conv_v.', '.attn.core.lconv3.'),
                    ('.mixer.norm_q.', '.attn.core.x_norm.'),
                    ('.mixer.norm_k.', '.attn.core.c_norm.'),
                    ('.mixer.norm.', '.attn.core.out_norm.'),
                    ('.mixer.proj_out.', '.attn.core.out_proj.'),
                    ('.mixer.skip', '.attn.core.skip_scale'),
                    ('.ffn.proj_in.', '.mlp.fc1.'),
                    ('.ffn.conv.', '.mlp.dwconv.'),
                    ('.ffn.proj_out.', '.mlp.fc2.'),
                ]:
                    name = name.replace(now, before)
                earlier[name] = value
            other.load_state_dict(earlier)
            outputs = [net(self.x, self.t, self.y) for net in (model, other)]
            self.assertTrue(torch.equal(*outputs))

    def test_guidance_of_one_is_the_model_and_larger_scales_move_away_from_no_class(self):
        model = awake(DiF(**SMALL))
        with torch.no_grad():
            with_class = model(self.x, self.t, self.y)
            without = model(self.x, self.t, torch.full_like(self.y, 1000))
            one = guided(model, 1.0)(self.x, self.t, self.y)
            two = guided(model, 2.0)(self.x, self.t, self.y)
        torch.testing.assert_close(one, with_class, atol=1e-5, rtol=1e-4)
        # DiT guides the first three channels of the noise and leaves the others alone.
        expected = with_class.clone()
        expected[:, :3] += with_class[:, :3] - without[:, :3]
        torch.testing.assert_close(two, expected, atol=1e-5, rtol=1e-4)


class TestData(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        generator = np.random.default_rng(0)
        for label, name in enumerate(['n01', 'n02']):
            (self.root / 'train' / name).mkdir(parents=True)
            for i in range(9):
                pixels = generator.integers(0, 255, (260 + i, 300, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(self.root / 'train' / name / f'{label}_{i}.png')
        index_images(self.root / 'train', self.root / 'images.npz')

    def batches(self, step, rank=0):
        dataset = ImageNet(self.root / 'train', self.root / 'images.npz', seed=42)
        return training_batches(dataset, 4, rank, 2, 0, step)

    def test_a_resumed_run_sees_the_same_batches(self):
        whole = list(itertools.islice(self.batches(0), 7))
        rest = list(itertools.islice(self.batches(3), 4))
        for (images, labels), (images_again, labels_again) in zip(whole[3:], rest):
            self.assertTrue(torch.equal(images, images_again))
            self.assertTrue(torch.equal(labels, labels_again))

    def test_processes_share_the_images_of_an_epoch(self):
        seen = [
            x for rank in (0, 1) for b, _ in itertools.islice(self.batches(0, rank), 4) for x in b
        ]
        self.assertEqual(len(seen), 16)
        self.assertEqual(len({x.numpy().tobytes() for x in seen}), 16)

    def test_samples_of_the_processes_take_turns(self):
        for rank in (0, 1):
            images = np.full((3, 256, 256, 3), rank, np.uint8)
            images[:, 0, 0, 0] = np.arange(3)
            np.save(self.root / f'images{rank}.npy', images)
            np.save(self.root / f'labels{rank}.npy', np.arange(3) * 10 + rank)
        merge(self.root, 2, 5)
        with np.load(self.root / 'samples.npz') as arrays:
            images = arrays['arr_0']
        self.assertEqual(images[:, 1, 1, 0].tolist(), [0, 1, 0, 1, 0])
        self.assertEqual(images[:, 0, 0, 0].tolist(), [0, 0, 1, 1, 2])
        self.assertEqual(np.load(self.root / 'labels.npy').tolist(), [0, 1, 10, 11, 20])
        self.assertFalse((self.root / 'images0.npy').exists())


if __name__ == '__main__':
    unittest.main()

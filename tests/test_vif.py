"""Tests of ViF and of the schedule of its training, on the CPU."""

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / 'classification'))
from config import _C  # noqa: E402
from models.vif import Fluxer, ViF, ViFBackbone  # noqa: E402
from utils.lr_scheduler import build_scheduler  # noqa: E402
from utils.optimizer import build_optimizer  # noqa: E402

SMALL = {'embed_dim': 16, 'depths': (1, 1, 2, 1), 'num_classes': 10}


def earlier_names(name):
    """The name that a part of ViF had in checkpoints of the first version."""
    for now, earlier in [
        ('embedding.', 'patch_embed.'),
        ('stages.', 'layers.'),
        ('.norm1.', '.ln_1.'),
        ('.norm2.', '.ln_2.'),
        ('.mixer.proj_in.', '.self_attention.in_proj.'),
        ('.mixer.conv_q.', '.self_attention.lconv1.'),
        ('.mixer.conv_v.', '.self_attention.lconv3.'),
        ('.mixer.norm_q.', '.self_attention.x_norm.'),
        ('.mixer.norm_k.', '.self_attention.c_norm.'),
        ('.mixer.norm.', '.self_attention.out_norm.'),
        ('.mixer.proj_out.', '.self_attention.out_proj.'),
        ('.mixer.skip', '.self_attention.skip_scale'),
        ('.ffn.proj_in.', '.mlp.fc1.'),
        ('.ffn.conv.', '.mlp.dwconv.'),
        ('.ffn.proj_out.', '.mlp.fc2.'),
    ]:
        name = name.replace(now, earlier)
    return name


class TestFluxer(unittest.TestCase):
    def test_is_a_circular_convolution_with_a_skip(self):
        height, width, dim = 4, 5, 3
        mixer = Fluxer(dim).double()
        # The transforms run in FP32, so the sum is compared at that precision.
        q, k = torch.randn(2, 1, height, width, dim, dtype=torch.float64)
        with torch.no_grad():
            mixer.skip.copy_(torch.randn(dim))
            y = mixer.convolve(q, k)[0]
        for i in range(height):
            for j in range(width):
                total = mixer.skip.detach() * q[0, i, j]
                for a in range(height):
                    for b in range(width):
                        offset = k[0, (i - a) % height, (j - b) % width]
                        total = total + q[0, a, b] * offset / (height * width) ** 0.5
                torch.testing.assert_close(y[i, j], total, atol=1e-5, rtol=1e-5)

    def test_every_output_depends_on_every_token(self):
        mixer = Fluxer(4)
        x = torch.randn(1, 6, 7, 4, requires_grad=True)
        mixer(x)[0, 0, 0].sum().backward()
        self.assertTrue((x.grad.abs().sum(-1) > 0).all())


class TestViF(unittest.TestCase):
    def test_backbone_returns_four_maps_of_any_image_size(self):
        maps = ViFBackbone(**SMALL)(torch.randn(1, 3, 64, 96))
        shapes = [tuple(m.shape) for m in maps]
        self.assertEqual(shapes, [(1, 16, 16, 24), (1, 32, 8, 12), (1, 64, 4, 6), (1, 128, 2, 3)])

    def test_checkpoints_with_earlier_names_load(self):
        torch.manual_seed(0)
        model, other = ViF(**SMALL).eval(), ViF(**SMALL).eval()
        other.load_state_dict({earlier_names(k): v for k, v in model.state_dict().items()})
        x = torch.randn(1, 3, 32, 32)
        self.assertTrue(torch.equal(model(x), other(x)))

    def test_recomputing_the_blocks_keeps_the_gradient(self):
        torch.manual_seed(0)
        model = ViF(**SMALL, drop_path_rate=0.0)
        other = ViF(**SMALL, drop_path_rate=0.0, use_checkpoint=True)
        other.load_state_dict(model.state_dict())
        x = torch.randn(2, 3, 32, 32)
        for net in (model, other):
            net(x).square().sum().backward()
        for p, q in zip(model.parameters(), other.parameters()):
            torch.testing.assert_close(p.grad, q.grad)


class TestTraining(unittest.TestCase):
    def setUp(self):
        self.config = _C.clone()
        self.config.TRAIN.EPOCHS = 10
        self.config.TRAIN.WARMUP_EPOCHS = 2
        self.model = ViF(**SMALL)
        self.optimizer = build_optimizer(self.config, self.model)

    def test_norms_and_biases_have_no_weight_decay(self):
        decay, no_decay = self.optimizer.param_groups
        self.assertEqual(no_decay['weight_decay'], 0.0)
        self.assertTrue(all(p.ndim > 1 for p in decay['params']))
        self.assertTrue(all(p.ndim == 1 for p in no_decay['params']))
        count = len(decay['params']) + len(no_decay['params'])
        self.assertEqual(count, len(list(self.model.parameters())))

    def test_rate_rises_linearly_and_then_falls_to_its_minimum(self):
        scheduler = build_scheduler(self.config, self.optimizer, steps_per_epoch=100)
        rates = []
        for step in range(1001):
            scheduler.step_update(step)
            rates.append(self.optimizer.param_groups[0]['lr'])
        self.assertAlmostEqual(rates[0], self.config.TRAIN.WARMUP_LR)
        self.assertEqual(max(rates), rates[200])
        self.assertTrue(all(a < b for a, b in zip(rates[:200], rates[1:201])))
        self.assertTrue(all(a > b for a, b in zip(rates[200:1000], rates[201:])))
        self.assertAlmostEqual(rates[-1], self.config.TRAIN.MIN_LR)


if __name__ == '__main__':
    unittest.main()

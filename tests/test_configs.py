"""Tests of the detection and segmentation configs; they need MMDetection and MMSegmentation."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / 'detection'))
try:
    import mmdet  # noqa: F401
    import mmseg  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest('needs MMDetection and MMSegmentation') from error

from mmengine.config import Config  # noqa: E402
from mmengine.optim import build_optim_wrapper  # noqa: E402
from mmengine.registry import MODELS, init_default_scope  # noqa: E402

import model  # noqa: F401, E402

CONFIGS = sorted(ROOT.glob('*/configs/vif/*_vif_*.py'))


class TestConfigs(unittest.TestCase):
    def test_every_model_has_its_config(self):
        self.assertEqual(len(CONFIGS), 15)

    def test_models_build_and_norms_get_the_intended_weight_decay(self):
        for path in CONFIGS:
            with self.subTest(path.stem):
                config = Config.fromfile(path)
                init_default_scope(config.default_scope)
                config.model.backbone.pretrained = None
                backbone = MODELS.build(config.model).backbone
                wrapper = build_optim_wrapper(backbone, config.optim_wrapper)
                names = {id(p): name for name, p in backbone.named_parameters()}
                for group in wrapper.optimizer.param_groups:
                    name = names[id(group['params'][0])]
                    decays = 'norm' not in name or '.norm1.' in name or '.norm2.' in name
                    self.assertEqual(group['weight_decay'] > 0, decays, name)


if __name__ == '__main__':
    unittest.main()

"""Register ViF as a backbone for MMDetection and MMSegmentation."""

import sys
from pathlib import Path

from mmengine.registry import MODELS

sys.path.append(str(Path(__file__).resolve().parents[1] / 'classification'))
from models.vif import ViFBackbone

MODELS.register_module(name='ViF', module=ViFBackbone)

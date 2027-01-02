[← Vision Fluxer](../README.md)

# Development and licenses

## Tests

```bash
python -m unittest discover tests       # CPU, about a minute
```

The tests of the configs are skipped without MMDetection and MMSegmentation.

## Code style

`pyproject.toml` holds the rules, for ruff 0.15.20:

```bash
ruff format .
ruff check .
shellcheck scripts/*.sh
```

- Lines have at most 100 characters and strings single quotes. Imports are sorted.
- Every module, class and function has a docstring that starts with one sentence on a line of its
  own; in tests the names say what they check. Shapes are written as `[B, H, W, C] -> [B, H, W, C]`.
- Comments above the code are sentences. Comments at the end of a line are short notes in lower
  case.
- Code and comments say what is done and why. Dates, results and decisions belong in the commit
  message.
- Scripts begin with what they do and how to call them.

## Code of others and licenses

The repository has the MIT license. These parts come from other projects:

| Files | Source | License |
|---|---|---|
| `classification/main.py`, `config.py`, `data/`, `utils/` | adapted from [Swin Transformer](https://github.com/microsoft/Swin-Transformer) | MIT |
| `classification/models/layers.py` | adapted from [MLLA](https://github.com/LeapLabTHU/MLLA) | MIT |
| `detection/tools/`, `detection/configs/` except `vif/` | [MMDetection](https://github.com/open-mmlab/mmdetection) | Apache 2.0 |
| `segmentation/tools/`, `segmentation/configs/` except `vif/` | [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) | Apache 2.0 |
| `generation/third_party/dit/` | [DiT](https://github.com/facebookresearch/DiT) | CC BY-NC 4.0 |
| `generation/third_party/adm/` | [ADM](https://github.com/openai/guided-diffusion) | MIT |

DiF builds on the code of DiT, whose license allows no commercial use.

[← Vision Fluxer](../README_CN.md)

# 开发和许可证

## 测试

```bash
python -m unittest discover tests       # CPU，约一分钟
```

没有安装 MMDetection 和 MMSegmentation 时，会跳过配置的测试。

## 代码规范

规则写在 `pyproject.toml`，对应 ruff 0.15.20：

```bash
ruff format .
ruff check .
shellcheck scripts/*.sh
```

- 每行最多 100 个字符，字符串用单引号，import 按顺序排列。
- 每个模块、类和函数都有 docstring，第一句单独成行；测试的名称直接说明检查什么。形状写成 `[B, H, W, C] -> [B, H, W, C]`。
- 代码上方的注释写成完整句子，行尾注释是小写短语。
- 代码和注释只说明做什么、为什么。日期、结果和决定写在 commit 信息里。
- 脚本开头说明用途和调用方法。

## 第三方代码和许可证

仓库使用 MIT 许可证。下列部分来自其他项目：

| 文件 | 来源 | 许可证 |
|---|---|---|
| `classification/main.py`、`config.py`、`data/`、`utils/` | 改自 [Swin Transformer](https://github.com/microsoft/Swin-Transformer) | MIT |
| `classification/models/layers.py` | 改自 [MLLA](https://github.com/LeapLabTHU/MLLA) | MIT |
| `detection/tools/`、`detection/configs/`（`vif/` 除外） | [MMDetection](https://github.com/open-mmlab/mmdetection) | Apache 2.0 |
| `segmentation/tools/`、`segmentation/configs/`（`vif/` 除外） | [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) | Apache 2.0 |
| `generation/third_party/dit/` | [DiT](https://github.com/facebookresearch/DiT) | CC BY-NC 4.0 |
| `generation/third_party/adm/` | [ADM](https://github.com/openai/guided-diffusion) | MIT |

DiF 建立在 DiT 的代码之上，该许可证不允许商业用途。

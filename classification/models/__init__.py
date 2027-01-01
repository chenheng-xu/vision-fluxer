"""The models, built from a config."""

from .vif import ViF, ViFBackbone

__all__ = ['ViF', 'ViFBackbone', 'build_model']


def build_model(config):
    """The classifier that `config` describes."""
    if config.MODEL.TYPE != 'vif':
        raise ValueError(f'unknown model: {config.MODEL.TYPE}')
    return ViF(
        in_channels=config.MODEL.VIF.IN_CHANNELS,
        num_classes=config.MODEL.NUM_CLASSES,
        embed_dim=config.MODEL.VIF.EMBED_DIM,
        depths=config.MODEL.VIF.DEPTHS,
        ffn_ratio=config.MODEL.VIF.FFN_RATIO,
        expand_ratio=config.MODEL.VIF.EXPAND_RATIO,
        drop_rate=config.MODEL.DROP_RATE,
        drop_path_rate=config.MODEL.DROP_PATH_RATE,
        use_checkpoint=config.TRAIN.USE_CHECKPOINT,
    )

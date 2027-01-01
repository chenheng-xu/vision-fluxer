"""The optimizer and a training step with mixed precision."""

import torch


def build_optimizer(config, model):
    """SGD or AdamW, without weight decay on biases, norms and the other vectors."""
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    no_decay = {name for name, p in parameters if p.ndim == 1 or name.endswith('.bias')}
    groups = [
        {'params': [p for name, p in parameters if name not in no_decay]},
        {'params': [p for name, p in parameters if name in no_decay], 'weight_decay': 0.0},
    ]
    options = config.TRAIN.OPTIMIZER
    common = {'lr': config.TRAIN.BASE_LR, 'weight_decay': config.TRAIN.WEIGHT_DECAY}
    name = options.NAME.lower()
    if name == 'sgd':
        return torch.optim.SGD(groups, momentum=options.MOMENTUM, nesterov=True, **common)
    if name == 'adamw':
        return torch.optim.AdamW(groups, eps=options.EPS, betas=options.BETAS, **common)
    raise ValueError(f'unknown optimizer: {options.NAME}')


class LossScaler:
    """Backward pass and optimizer step with a scaled loss, for mixed precision."""

    def __init__(self):
        self.scaler = torch.cuda.amp.GradScaler()

    def __call__(self, loss, optimizer, parameters, clip_grad, update):
        """Add the gradients of `loss`, and with `update` clip them and take a step.

        Returns the norm of the gradients before the clipping, or None without `update`.
        """
        self.scaler.scale(loss).backward()
        if not update:
            return None
        self.scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
        self.scaler.step(optimizer)
        self.scaler.update()
        return norm

    def scale(self):
        """The factor on the loss at present."""
        return self.scaler.get_scale()

    def state_dict(self):
        """State for a checkpoint."""
        return self.scaler.state_dict()

    def load_state_dict(self, state):
        """Restore the state from a checkpoint."""
        self.scaler.load_state_dict(state)

"""Learning rate per step: a linear warmup, then one of four schedules."""

import bisect
import math


class WarmupScheduler:
    """Set the learning rate of every parameter group from the number of the step.

    The rate grows linearly from `warmup_lr` over `warmup_steps` steps. After them
    `schedule(step, base_lr)` gives the rate, where `base_lr` is the rate that the group had when
    the scheduler was made. All of it follows from the config, so there is no state to save.
    """

    def __init__(self, optimizer, schedule, warmup_steps, warmup_lr):
        self.optimizer = optimizer
        self.schedule = schedule
        self.warmup_steps = warmup_steps
        self.warmup_lr = warmup_lr
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        if warmup_steps:
            self.step_update(0)

    def rate(self, step, base_lr):
        """Learning rate at `step` for a group with the peak `base_lr`."""
        if step < self.warmup_steps:
            return self.warmup_lr + step * ((base_lr - self.warmup_lr) / self.warmup_steps)
        return self.schedule(step, base_lr)

    def step_update(self, step):
        """Set the rates for `step`."""
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group['lr'] = self.rate(step, base_lr)


def build_scheduler(config, optimizer, steps_per_epoch):
    """The scheduler that `config.TRAIN.LR_SCHEDULER` names."""
    options = config.TRAIN.LR_SCHEDULER
    total = int(config.TRAIN.EPOCHS * steps_per_epoch)
    warmup = int(config.TRAIN.WARMUP_EPOCHS * steps_per_epoch)
    min_lr = config.TRAIN.MIN_LR
    decay_steps = int(options.DECAY_EPOCHS * steps_per_epoch)
    milestones = [epoch * steps_per_epoch for epoch in options.MULTISTEPS]

    def cosine(step, base_lr):
        start = warmup if options.WARMUP_PREFIX else 0
        length = total - start
        if step - start >= length:
            return min_lr
        return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * (step - start) / length))

    def linear(step, base_lr):
        return base_lr - (base_lr - base_lr * 0.01) * ((step - warmup) / (total - warmup))

    def step_decay(step, base_lr):
        return base_lr * options.DECAY_RATE ** (step // decay_steps)

    def multistep(step, base_lr):
        return base_lr * options.GAMMA ** bisect.bisect_right(milestones, step)

    schedules = {'cosine': cosine, 'linear': linear, 'step': step_decay, 'multistep': multistep}
    return WarmupScheduler(optimizer, schedules[options.NAME], warmup, config.TRAIN.WARMUP_LR)

"""Checkpoints: what a run saves, and how it starts from them or goes on.

A checkpoint holds the model (`model`), its moving average (`model_ema`), the optimizer, the loss
scaler, the epoch, and the best top-1 accuracies so far of both models.
"""

import os

import torch


def read(path):
    """The checkpoint at a path or an https address, on the CPU."""
    if path.startswith('https'):
        return torch.hub.load_state_dict_from_url(path, map_location='cpu', check_hash=True)
    return torch.load(path, map_location='cpu', weights_only=False)


def save(path, config, epoch, model, model_ema, optimizer, scaler, best, best_ema):
    """Write a checkpoint. A break during the writing leaves the earlier file as it was."""
    state = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scaler': scaler.state_dict(),
        'epoch': epoch,
        'config': config,
        'max_accuracy': best,
    }
    if model_ema is not None:
        state['model_ema'] = model_ema.ema.state_dict()
        state['max_accuracy_ema'] = best_ema
    torch.save(state, f'{path}.partial')
    os.replace(f'{path}.partial', path)


def load_weights(path, model, model_ema, logger):
    """Load both models. The average starts from the model if the checkpoint has none."""
    state = read(path)
    logger.info(f'{path}, model: {model.load_state_dict(state["model"], strict=False)}')
    if model_ema is not None:
        key = 'model_ema' if 'model_ema' in state else 'model'
        message = model_ema.ema.load_state_dict(state[key], strict=False)
        logger.info(f'{path}, {key} for the average: {message}')
    return state


def resume(path, model, model_ema, optimizer, scaler, logger):
    """Load everything that a run needs to go on.

    Returns the epoch to start with and the best accuracies of the model and of its average.
    """
    state = load_weights(path, model, model_ema, logger)
    optimizer.load_state_dict(state['optimizer'])
    scaler.load_state_dict(state['scaler'])
    # Earlier checkpoints have the best accuracy of the average under a misspelled key.
    best_ema = state.get('max_accuracy_ema', state.get('max_accuray_ema', 0.0))
    return state['epoch'] + 1, state.get('max_accuracy', 0.0), best_ema


def newest(folder):
    """Path of the newest checkpoint in a folder that can be read, or None."""
    if not os.path.isdir(folder):
        return None
    paths = [os.path.join(folder, name) for name in os.listdir(folder) if name.endswith('.pth')]
    for path in sorted(paths, key=os.path.getmtime, reverse=True):
        try:
            read(path)
        except Exception as error:  # a file that was not written to its end
            print(f'cannot read {path}: {error}')
        else:
            return path
    return None

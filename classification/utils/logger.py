# Adapted from Swin Transformer (https://github.com/microsoft/Swin-Transformer).
# Copyright (c) 2021 Microsoft, MIT License, written by Ze Liu
"""Log of a run, on the screen and in one file per process."""

import logging
import os
import sys

FORMAT = '[%(asctime)s %(name)s] (%(filename)s %(lineno)d): %(levelname)s %(message)s'


def create_logger(output_dir, rank, name):
    """Logger that writes to `log_rank<rank>.txt`, and on rank 0 to the screen as well."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    handlers = [logging.FileHandler(os.path.join(output_dir, f'log_rank{rank}.txt'), mode='a')]
    if rank == 0:
        handlers.append(logging.StreamHandler(sys.stdout))
    for handler in handlers:
        handler.setFormatter(logging.Formatter(FORMAT, datefmt='%Y-%m-%d %H:%M:%S'))
        logger.addHandler(handler)
    return logger

"""
Miscellaneous utility helpers.
"""

from __future__ import annotations

import logging
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy and PyTorch for reproducibility.

    Parameters
    ----------
    seed:
        Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_str: str | None = None) -> str:
    """Resolve the device string, auto-detecting CUDA if not specified.

    Parameters
    ----------
    device_str:
        Explicit device string (e.g. ``'cuda'``, ``'cpu'``).  Pass ``None``
        to auto-detect.

    Returns
    -------
    str
        A PyTorch device string.
    """
    if device_str is not None:
        return device_str
    return "cuda" if torch.cuda.is_available() else "cpu"


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logger with a sensible default format.

    Parameters
    ----------
    level:
        Logging level (default: ``logging.INFO``).
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

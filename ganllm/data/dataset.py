"""
Dataset utilities for the Adversarial GRPO Refinement Framework.

Supports loading plain-text files (one passage per line or whole-file mode)
that represent human-written content (newspaper articles, books, etc.).
"""

from __future__ import annotations

import os
import random
from typing import List, Optional, Tuple

import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """A simple dataset of raw text passages loaded from plain-text files.

    Each *passage* is a non-empty stripped line from the source files.  Files
    that contain fewer than ``min_length`` characters after stripping are
    silently skipped so that very short fragments do not pollute training.

    Parameters
    ----------
    paths:
        One or more paths to plain-text files.  Glob patterns are **not**
        expanded here — callers should expand them before passing.
    max_passages:
        Cap the total number of passages retained (``None`` → unlimited).
    min_length:
        Minimum character length a line must have to be included.
    """

    def __init__(
        self,
        paths: List[str],
        max_passages: Optional[int] = None,
        min_length: int = 50,
    ) -> None:
        self.passages: List[str] = []
        for path in paths:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Data file not found: {path!r}")
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if len(line) >= min_length:
                        self.passages.append(line)
                        if max_passages and len(self.passages) >= max_passages:
                            break
            if max_passages and len(self.passages) >= max_passages:
                break

        if not self.passages:
            raise ValueError(
                "No valid passages found in the provided data paths.  "
                "Check that the files exist and contain text longer than "
                f"min_length={min_length}."
            )

    def __len__(self) -> int:
        return len(self.passages)

    def __getitem__(self, idx: int) -> str:
        return self.passages[idx]


def split_dataset(
    dataset: TextDataset,
    train_fraction: float = 0.9,
    seed: int = 42,
) -> Tuple[TextDataset, TextDataset]:
    """Split a :class:`TextDataset` into train / validation subsets.

    Returns two new :class:`TextDataset` instances that share no passages.

    Parameters
    ----------
    dataset:
        The full dataset to split.
    train_fraction:
        Fraction of passages placed into the training set.
    seed:
        Random seed for reproducibility.
    """
    passages = list(dataset.passages)
    rng = random.Random(seed)
    rng.shuffle(passages)
    split_idx = int(len(passages) * train_fraction)
    train_ds = _passages_to_dataset(passages[:split_idx])
    val_ds = _passages_to_dataset(passages[split_idx:])
    return train_ds, val_ds


def _passages_to_dataset(passages: List[str]) -> TextDataset:
    """Create a :class:`TextDataset` directly from a list of passages without
    reading files."""
    obj = object.__new__(TextDataset)
    obj.passages = passages
    return obj


def collate_texts(batch: List[str]) -> List[str]:
    """Trivial collate function — returns the batch as-is (list of strings).

    HuggingFace tokenisers accept lists of strings directly, so no tensor
    conversion is needed at collation time.
    """
    return batch

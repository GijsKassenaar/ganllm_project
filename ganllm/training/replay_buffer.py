"""
Experience Replay Buffer.

The replay buffer stores past (prompt, generated_text, reward) triples and
provides random mini-batches to stabilise GRPO training and mitigate reward
hacking by preventing the generator from over-optimising on the most recent
discriminator snapshot.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple


@dataclass
class Experience:
    """A single stored experience triple."""

    prompt: str
    generated_text: str
    reward: float


class ReplayBuffer:
    """Fixed-capacity circular buffer of :class:`Experience` objects.

    Parameters
    ----------
    capacity:
        Maximum number of experiences to retain.  When the buffer is full the
        oldest entry is evicted (FIFO).
    seed:
        Random seed used when sampling mini-batches.
    """

    def __init__(self, capacity: int = 1000, seed: int = 42) -> None:
        self._buffer: Deque[Experience] = deque(maxlen=capacity)
        self._rng = random.Random(seed)

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add(self, prompt: str, generated_text: str, reward: float) -> None:
        """Push one experience into the buffer."""
        self._buffer.append(Experience(prompt, generated_text, reward))

    def add_batch(
        self,
        prompts: List[str],
        generated_texts: List[str],
        rewards: List[float],
    ) -> None:
        """Push a batch of experiences into the buffer."""
        for p, t, r in zip(prompts, generated_texts, rewards):
            self.add(p, t, r)

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def sample(
        self, batch_size: int
    ) -> Tuple[List[str], List[str], List[float]]:
        """Draw *batch_size* experiences uniformly at random (with replacement
        if the buffer contains fewer items than requested).

        Returns
        -------
        Tuple of three lists: (prompts, generated_texts, rewards).
        """
        n = len(self._buffer)
        if n == 0:
            return [], [], []
        k = min(batch_size, n)
        sampled: List[Experience] = self._rng.choices(list(self._buffer), k=k)
        prompts = [e.prompt for e in sampled]
        texts = [e.generated_text for e in sampled]
        rewards = [e.reward for e in sampled]
        return prompts, texts, rewards

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._buffer)

    @property
    def is_empty(self) -> bool:
        """True when the buffer contains no experiences."""
        return len(self._buffer) == 0

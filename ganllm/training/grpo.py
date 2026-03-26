"""
GRPO (Group Relative Policy Optimization) reward and advantage utilities.

This module provides the core mathematical machinery for the adversarial reward
signal:

1. **Adversarial rewards** — derived from the discriminator's P(human | text).
2. **Advantage normalisation** — group-relative baseline subtraction as
   described in the GRPO paper.
3. **GRPO loss** — importance-ratio clipped policy-gradient objective with a
   KL-divergence penalty.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Reward computation
# ---------------------------------------------------------------------------


def compute_adversarial_rewards(
    discriminator_probs: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Convert discriminator probabilities into normalised adversarial rewards.

    The raw reward is ``P(human | text)`` from the discriminator.  We
    normalise across the batch to zero-mean, unit-variance to reduce variance
    in the policy gradient and prevent reward-scale drift between rounds.

    Parameters
    ----------
    discriminator_probs:
        Shape ``(N,)`` — discriminator output P(human | text) ∈ [0, 1].
    eps:
        Small constant added to the standard deviation for numerical
        stability.

    Returns
    -------
    torch.Tensor
        Shape ``(N,)`` — normalised rewards with mean ≈ 0, std ≈ 1.
    """
    rewards = discriminator_probs.float()
    mean = rewards.mean()
    std = rewards.std().clamp(min=eps)
    return (rewards - mean) / std


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute group-relative advantages for GRPO.

    The rewards tensor is assumed to be laid out in contiguous groups of
    ``group_size`` — i.e. ``rewards[i*group_size : (i+1)*group_size]``
    corresponds to the *G* samples generated for the *i*-th prompt.

    Within each group the advantage is computed as::

        A_j = (r_j - mean(group)) / (std(group) + eps)

    Parameters
    ----------
    rewards:
        Shape ``(N,)`` where ``N`` must be divisible by ``group_size``.
    group_size:
        Number of samples per prompt (G in the GRPO paper).
    eps:
        Numerical stability constant.

    Returns
    -------
    torch.Tensor
        Shape ``(N,)`` — group-normalised advantages.
    """
    if rewards.numel() % group_size != 0:
        raise ValueError(
            f"rewards length ({rewards.numel()}) must be divisible by "
            f"group_size ({group_size})."
        )
    reshaped = rewards.view(-1, group_size)          # (num_prompts, G)
    group_mean = reshaped.mean(dim=1, keepdim=True)  # (num_prompts, 1)
    group_std = reshaped.std(dim=1, keepdim=True).clamp(min=eps)
    advantages = (reshaped - group_mean) / group_std
    return advantages.view(-1)                       # (N,)


# ---------------------------------------------------------------------------
# GRPO policy-gradient loss
# ---------------------------------------------------------------------------


def grpo_loss(
    log_probs_new: torch.Tensor,
    log_probs_old: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float = 0.2,
    kl_coeff: float = 0.1,
    entropy: torch.Tensor | None = None,
    entropy_coeff: float = 0.01,
) -> Tuple[torch.Tensor, dict]:
    """Compute the GRPO objective.

    The loss combines:

    * **Clipped policy-gradient** (PPO-style importance-ratio clipping):

      .. math::
          L_{\\text{PG}} = -\\mathbb{E}\\bigl[
              \\min\\bigl(r_t A_t,\\;
              \\text{clip}(r_t, 1-\\epsilon, 1+\\epsilon) A_t\\bigr)
          \\bigr]

    * **KL-divergence penalty** between the new and old policy:

      .. math::
          L_{\\text{KL}} = \\beta \\cdot \\text{KL}(\\pi_{\\text{old}} \\| \\pi_{\\text{new}})

    * Optional **entropy bonus** to encourage exploration.

    Parameters
    ----------
    log_probs_new:
        Shape ``(N,)`` — mean per-token log-probs under the *current* policy.
    log_probs_old:
        Shape ``(N,)`` — mean per-token log-probs under the *old* policy
        (treated as constant; no gradients should flow through it).
    advantages:
        Shape ``(N,)`` — group-normalised advantages.
    clip_epsilon:
        PPO clipping range ε.
    kl_coeff:
        Coefficient β for the KL penalty.
    entropy:
        Optional shape ``(N,)`` per-sequence entropy.  If ``None``, the
        entropy bonus is skipped.
    entropy_coeff:
        Coefficient for the entropy bonus.

    Returns
    -------
    Tuple[torch.Tensor, dict]
        ``(total_loss, metrics_dict)`` where *metrics_dict* contains
        individual loss components for logging.
    """
    log_probs_old = log_probs_old.detach()

    # Importance ratio r_t = π_new / π_old in log space.
    log_ratio = log_probs_new - log_probs_old  # (N,)
    ratio = log_ratio.exp()                    # (N,)

    # Clipped surrogate objective.
    surr1 = ratio * advantages
    surr2 = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages
    pg_loss = -torch.min(surr1, surr2).mean()

    # KL divergence: KL(old || new) ≈ log(π_old/π_new) when old ≈ new.
    # Using the reverse KL for simplicity: log(r_t) - (r_t - 1)
    kl = (log_ratio - (ratio - 1)).mean()
    kl_loss = kl_coeff * kl

    total_loss = pg_loss + kl_loss

    metrics: dict = {
        "pg_loss": pg_loss.item(),
        "kl": kl.item(),
        "kl_loss": kl_loss.item(),
    }

    if entropy is not None:
        entropy_loss = -entropy_coeff * entropy.mean()
        total_loss = total_loss + entropy_loss
        metrics["entropy_loss"] = entropy_loss.item()

    metrics["total_loss"] = total_loss.item()
    return total_loss, metrics

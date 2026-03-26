"""
Central configuration dataclass for the Adversarial GRPO Refinement Framework.

All hyper-parameters, model identifiers, and file paths are collected here so
that training scripts only need to import one object.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TrainingConfig:
    # ------------------------------------------------------------------ #
    # Model identifiers (HuggingFace Hub names or local paths)
    # ------------------------------------------------------------------ #
    generator_model_name: str = "gpt2"
    """HuggingFace model used as the *generator* (G_θ).  Will be fine-tuned."""

    reverse_prompt_model_name: str = "gpt2"
    """HuggingFace model used as the frozen *reverse-prompt* encoder (LLM-E).
    Given a human-written text it generates a conditioning prompt for G_θ."""

    discriminator_backbone_name: str = "distilbert-base-uncased"
    """HuggingFace encoder backbone for the *discriminator* (D_φ)."""

    # ------------------------------------------------------------------ #
    # Data
    # ------------------------------------------------------------------ #
    data_paths: List[str] = field(default_factory=list)
    """Paths to plain-text files (newspaper articles, books, …)."""

    max_seq_len: int = 512
    """Maximum token length for human-written reference texts."""

    train_split: float = 0.9
    """Fraction of data used for training; remainder is validation."""

    # ------------------------------------------------------------------ #
    # GRPO / generator training
    # ------------------------------------------------------------------ #
    grpo_group_size: int = 8
    """Number of samples drawn per prompt when computing group-relative
    advantages (G in the GRPO paper)."""

    generator_max_new_tokens: int = 256
    """Maximum number of tokens the generator produces per prompt."""

    generator_lr: float = 5e-5
    """Initial learning rate for the generator optimizer."""

    generator_lr_min: float = 1e-6
    """Minimum learning rate reached by the cosine schedule."""

    kl_coeff: float = 0.1
    """KL-divergence penalty coefficient (between updated and reference policy).
    Prevents the generator from deviating too far from the base distribution."""

    clip_epsilon: float = 0.2
    """PPO-style importance-ratio clipping range for GRPO."""

    entropy_coeff: float = 0.01
    """Entropy bonus coefficient to encourage exploration."""

    # ------------------------------------------------------------------ #
    # Discriminator training
    # ------------------------------------------------------------------ #
    discriminator_lr: float = 2e-5
    """Initial learning rate for the discriminator optimizer."""

    discriminator_lr_min: float = 1e-6
    """Minimum learning rate reached by the cosine schedule."""

    discriminator_train_steps: int = 1
    """How many discriminator gradient steps to take per adversarial round."""

    # ------------------------------------------------------------------ #
    # Experience replay buffer
    # ------------------------------------------------------------------ #
    replay_buffer_size: int = 1000
    """Maximum number of (prompt, generated_text, reward) triples kept in the
    experience replay buffer."""

    replay_batch_size: int = 16
    """Number of samples drawn from the replay buffer per GRPO update."""

    # ------------------------------------------------------------------ #
    # Adversarial training loop
    # ------------------------------------------------------------------ #
    num_adversarial_rounds: int = 100
    """Total number of adversarial rounds (each round = one G update + one D
    update)."""

    generator_train_steps: int = 1
    """How many generator gradient steps to take per adversarial round."""

    batch_size: int = 4
    """Number of human-text samples processed per adversarial round."""

    # ------------------------------------------------------------------ #
    # Checkpointing & logging
    # ------------------------------------------------------------------ #
    output_dir: str = "checkpoints"
    """Directory where model checkpoints and logs are saved."""

    save_every_n_rounds: int = 10
    """Save a checkpoint every N adversarial rounds."""

    log_every_n_rounds: int = 1
    """Log metrics every N adversarial rounds."""

    seed: int = 42
    """Global random seed."""

    # ------------------------------------------------------------------ #
    # Hardware
    # ------------------------------------------------------------------ #
    device: Optional[str] = None
    """PyTorch device string (e.g. 'cuda', 'cpu').  Auto-detected if None."""

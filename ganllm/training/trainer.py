"""
Adversarial Training Loop.

Implements the minimax game between the generator G_θ and the discriminator
D_φ using GRPO for the generator update:

    min_G  max_D  E[log D(x)] + E[log(1 - D(G(p)))]

where *x* is a human-written passage and *p* is the conditioning prompt
produced by the frozen reverse-prompt model LLM-E.

Training alternates between:
  1. **Discriminator phase** — update D_φ to better separate human from
     generated text.
  2. **Generator phase** — update G_θ via GRPO to maximise P(human | G(p)).

An experience replay buffer is maintained to reduce variance and prevent
reward hacking.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from ganllm.config import TrainingConfig
from ganllm.data.dataset import TextDataset, collate_texts
from ganllm.models.discriminator import Discriminator
from ganllm.models.generator import Generator
from ganllm.models.reverse_prompt_model import ReversePromptModel
from ganllm.training.grpo import (
    compute_adversarial_rewards,
    compute_group_advantages,
    grpo_loss,
)
from ganllm.training.replay_buffer import ReplayBuffer

logger = logging.getLogger(__name__)


class AdversarialTrainer:
    """Orchestrates the minimax adversarial training loop.

    Parameters
    ----------
    config:
        Hyper-parameter configuration.
    generator:
        The trainable generator model G_θ.
    discriminator:
        The trainable discriminator model D_φ.
    reverse_prompt_model:
        The frozen reverse-prompt encoder LLM-E.
    train_dataset:
        Dataset of human-written texts used for training.
    val_dataset:
        Dataset of human-written texts used for validation (optional).
    """

    def __init__(
        self,
        config: TrainingConfig,
        generator: Generator,
        discriminator: Discriminator,
        reverse_prompt_model: ReversePromptModel,
        train_dataset: TextDataset,
        val_dataset: Optional[TextDataset] = None,
    ) -> None:
        self.config = config
        self.generator = generator
        self.discriminator = discriminator
        self.llm_e = reverse_prompt_model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        self.replay_buffer = ReplayBuffer(
            capacity=config.replay_buffer_size,
            seed=config.seed,
        )

        # ---------------------------------------------------------------- #
        # Optimisers
        # ---------------------------------------------------------------- #
        self.gen_optimizer = AdamW(
            self.generator.parameters(),
            lr=config.generator_lr,
        )
        self.disc_optimizer = AdamW(
            self.discriminator.parameters(),
            lr=config.discriminator_lr,
        )

        # ---------------------------------------------------------------- #
        # Dynamic LR schedulers (cosine annealing)
        # ---------------------------------------------------------------- #
        self.gen_scheduler = CosineAnnealingLR(
            self.gen_optimizer,
            T_max=config.num_adversarial_rounds,
            eta_min=config.generator_lr_min,
        )
        self.disc_scheduler = CosineAnnealingLR(
            self.disc_optimizer,
            T_max=config.num_adversarial_rounds,
            eta_min=config.discriminator_lr_min,
        )

        # ---------------------------------------------------------------- #
        # Data loader
        # ---------------------------------------------------------------- #
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=collate_texts,
            drop_last=False,
        )
        self._train_iter = iter(self.train_loader)

        os.makedirs(config.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Training entry point
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Run the full adversarial training loop."""
        logger.info("Starting adversarial training for %d rounds.", self.config.num_adversarial_rounds)

        for round_idx in range(1, self.config.num_adversarial_rounds + 1):
            human_batch = self._next_batch()

            # 1. Generate conditioning prompts from LLM-E.
            prompts = self.llm_e.generate_prompts(human_batch)

            # 2. Generate text samples (group_size completions per prompt).
            all_prompts: List[str] = []
            all_generated: List[str] = []
            for prompt in prompts:
                for _ in range(self.config.grpo_group_size):
                    all_prompts.append(prompt)
            all_generated = self.generator.generate_texts(
                all_prompts,
                max_new_tokens=self.config.generator_max_new_tokens,
            )

            # 3. Compute discriminator rewards.
            disc_metrics = self._discriminator_step(human_batch, all_generated)

            # 4. Compute rewards and store in replay buffer.
            with torch.no_grad():
                raw_rewards = self.discriminator.get_rewards(all_generated)
            rewards_norm = compute_adversarial_rewards(raw_rewards)
            self.replay_buffer.add_batch(
                all_prompts,
                all_generated,
                rewards_norm.tolist(),
            )

            # 5. Generator GRPO update.
            gen_metrics = self._generator_step(all_prompts, all_generated, rewards_norm)

            # 6. Advance LR schedules.
            self.gen_scheduler.step()
            self.disc_scheduler.step()

            # 7. Logging.
            if round_idx % self.config.log_every_n_rounds == 0:
                metrics = {
                    "round": round_idx,
                    "gen_lr": self.gen_scheduler.get_last_lr()[0],
                    "disc_lr": self.disc_scheduler.get_last_lr()[0],
                    "replay_buffer_size": len(self.replay_buffer),
                    **disc_metrics,
                    **gen_metrics,
                }
                self._log_metrics(metrics)

            # 8. Checkpointing.
            if round_idx % self.config.save_every_n_rounds == 0:
                self._save_checkpoint(round_idx)

        logger.info("Training complete.")
        self._save_checkpoint("final")

    # ------------------------------------------------------------------
    # Discriminator update
    # ------------------------------------------------------------------

    def _discriminator_step(
        self,
        human_texts: List[str],
        fake_texts: List[str],
    ) -> Dict[str, float]:
        """Run one or more discriminator gradient updates.

        Returns a dict of loss metrics for logging.
        """
        self.discriminator.train()
        total_loss = 0.0
        for _ in range(self.config.discriminator_train_steps):
            self.disc_optimizer.zero_grad()
            loss = self.discriminator.compute_loss(human_texts, fake_texts)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.discriminator.parameters(), max_norm=1.0
            )
            self.disc_optimizer.step()
            total_loss += loss.item()
        self.discriminator.eval()
        return {"disc_loss": total_loss / max(1, self.config.discriminator_train_steps)}

    # ------------------------------------------------------------------
    # Generator GRPO update
    # ------------------------------------------------------------------

    def _generator_step(
        self,
        prompts: List[str],
        generated_texts: List[str],
        rewards: torch.Tensor,
    ) -> Dict[str, float]:
        """Run one or more generator GRPO updates.

        Also draws from the replay buffer to mix in past experiences.
        Returns a dict of loss metrics for logging.
        """
        self.generator.train()
        total_metrics: Dict[str, float] = {}

        for step in range(self.config.generator_train_steps):
            # Mix current batch with replay samples.
            cur_prompts = list(prompts)
            cur_texts = list(generated_texts)
            cur_rewards = rewards.tolist()

            if not self.replay_buffer.is_empty:
                rp, rt, rr = self.replay_buffer.sample(self.config.replay_batch_size)
                cur_prompts += rp
                cur_texts += rt
                cur_rewards += rr

            cur_rewards_t = torch.tensor(
                cur_rewards, dtype=torch.float32, device=self.config.device or "cpu"
            )

            # Compute group advantages (only on current batch, not replay).
            n_current = len(prompts)
            current_rewards = cur_rewards_t[:n_current]
            adv_current = compute_group_advantages(
                current_rewards, self.config.grpo_group_size
            )
            # For replay samples, use rewards as advantages directly.
            adv_replay = cur_rewards_t[n_current:] if len(cur_rewards) > n_current else torch.tensor([], device=cur_rewards_t.device)
            advantages = torch.cat([adv_current, adv_replay])

            # Compute log-probs under current policy.
            log_probs_new = self.generator.compute_log_probs(cur_prompts, cur_texts)

            # Use log_probs_new as a proxy for old log-probs on first update,
            # or recompute from the reference model if available.
            log_probs_old = log_probs_new.detach()

            loss, metrics = grpo_loss(
                log_probs_new=log_probs_new,
                log_probs_old=log_probs_old,
                advantages=advantages,
                clip_epsilon=self.config.clip_epsilon,
                kl_coeff=self.config.kl_coeff,
                entropy_coeff=self.config.entropy_coeff,
            )

            self.gen_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.generator.parameters(), max_norm=1.0
            )
            self.gen_optimizer.step()

            total_metrics = {f"gen_{k}": v for k, v in metrics.items()}

        self.generator.eval()
        return total_metrics

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _next_batch(self) -> List[str]:
        """Return the next mini-batch of human texts, cycling the loader."""
        try:
            return next(self._train_iter)
        except StopIteration:
            self._train_iter = iter(self.train_loader)
            return next(self._train_iter)

    def _log_metrics(self, metrics: Dict) -> None:
        parts = "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())
        logger.info("[Round %d] %s", metrics.get("round", "?"), parts)

    def _save_checkpoint(self, tag) -> None:
        ckpt_dir = os.path.join(self.config.output_dir, f"round_{tag}")
        os.makedirs(ckpt_dir, exist_ok=True)
        self.generator.save_pretrained(os.path.join(ckpt_dir, "generator"))
        torch.save(
            self.discriminator.state_dict(),
            os.path.join(ckpt_dir, "discriminator.pt"),
        )
        logger.info("Checkpoint saved to %s", ckpt_dir)

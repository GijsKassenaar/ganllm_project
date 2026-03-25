"""Tests for ganllm.training.grpo reward and loss utilities."""

import pytest
import torch

from ganllm.training.grpo import (
    compute_adversarial_rewards,
    compute_group_advantages,
    grpo_loss,
)


class TestComputeAdversarialRewards:
    def test_output_shape(self):
        probs = torch.tensor([0.1, 0.5, 0.9, 0.3])
        rewards = compute_adversarial_rewards(probs)
        assert rewards.shape == probs.shape

    def test_normalised_mean_near_zero(self):
        probs = torch.rand(32)
        rewards = compute_adversarial_rewards(probs)
        assert abs(rewards.mean().item()) < 1e-5

    def test_normalised_std_near_one(self):
        probs = torch.rand(32)
        rewards = compute_adversarial_rewards(probs)
        assert abs(rewards.std().item() - 1.0) < 0.05

    def test_constant_input_does_not_crash(self):
        # All same values → std = 0, should be clamped, not NaN/Inf.
        probs = torch.ones(8) * 0.5
        rewards = compute_adversarial_rewards(probs)
        assert torch.isfinite(rewards).all()


class TestComputeGroupAdvantages:
    def test_output_shape(self):
        rewards = torch.randn(16)
        adv = compute_group_advantages(rewards, group_size=4)
        assert adv.shape == rewards.shape

    def test_group_mean_near_zero(self):
        rewards = torch.randn(12)
        adv = compute_group_advantages(rewards, group_size=3)
        # Each group's advantages should sum to ~0.
        groups = adv.view(-1, 3)
        assert (groups.mean(dim=1).abs() < 1e-5).all()

    def test_raises_on_bad_group_size(self):
        with pytest.raises(ValueError, match="divisible"):
            compute_group_advantages(torch.randn(7), group_size=3)


class TestGrpoLoss:
    def _make_inputs(self, n=8):
        log_probs_new = torch.randn(n, requires_grad=True)
        log_probs_old = torch.randn(n)
        advantages = torch.randn(n)
        return log_probs_new, log_probs_old, advantages

    def test_returns_scalar_loss(self):
        lp_new, lp_old, adv = self._make_inputs()
        loss, metrics = grpo_loss(lp_new, lp_old, adv)
        assert loss.shape == torch.Size([])

    def test_loss_is_finite(self):
        lp_new, lp_old, adv = self._make_inputs()
        loss, _ = grpo_loss(lp_new, lp_old, adv)
        assert torch.isfinite(loss)

    def test_metrics_keys_present(self):
        lp_new, lp_old, adv = self._make_inputs()
        _, metrics = grpo_loss(lp_new, lp_old, adv)
        for key in ("pg_loss", "kl", "kl_loss", "total_loss"):
            assert key in metrics, f"Missing key: {key}"

    def test_entropy_bonus_key(self):
        lp_new, lp_old, adv = self._make_inputs()
        entropy = torch.rand(8)
        _, metrics = grpo_loss(lp_new, lp_old, adv, entropy=entropy)
        assert "entropy_loss" in metrics

    def test_backward_does_not_crash(self):
        lp_new, lp_old, adv = self._make_inputs()
        loss, _ = grpo_loss(lp_new, lp_old, adv)
        loss.backward()
        assert lp_new.grad is not None

    def test_old_log_probs_detached(self):
        """log_probs_old gradients must not flow back."""
        lp_new = torch.randn(4, requires_grad=True)
        lp_old = torch.randn(4, requires_grad=True)
        adv = torch.randn(4)
        loss, _ = grpo_loss(lp_new, lp_old, adv)
        loss.backward()
        assert lp_old.grad is None

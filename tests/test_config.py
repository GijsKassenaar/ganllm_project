"""Tests for ganllm.config.TrainingConfig."""

import dataclasses

from ganllm.config import TrainingConfig


class TestTrainingConfig:
    def test_default_instantiation(self):
        cfg = TrainingConfig()
        assert cfg.generator_model_name == "gpt2"
        assert cfg.grpo_group_size == 8
        assert cfg.kl_coeff == 0.1
        assert cfg.clip_epsilon == 0.2

    def test_override_fields(self):
        cfg = TrainingConfig(
            generator_model_name="gpt2-medium",
            num_adversarial_rounds=50,
            batch_size=8,
        )
        assert cfg.generator_model_name == "gpt2-medium"
        assert cfg.num_adversarial_rounds == 50
        assert cfg.batch_size == 8

    def test_is_dataclass(self):
        assert dataclasses.is_dataclass(TrainingConfig)

    def test_data_paths_default_empty(self):
        cfg = TrainingConfig()
        assert cfg.data_paths == []

    def test_device_default_none(self):
        cfg = TrainingConfig()
        assert cfg.device is None

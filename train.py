"""
Main training entry point for the Adversarial GRPO Refinement Framework.

Usage example::

    python train.py \\
        --data_paths data/articles.txt data/books.txt \\
        --generator_model_name gpt2 \\
        --discriminator_backbone_name distilbert-base-uncased \\
        --num_adversarial_rounds 200 \\
        --output_dir checkpoints/run_001
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys

from ganllm.config import TrainingConfig
from ganllm.data.dataset import TextDataset, split_dataset
from ganllm.models.discriminator import Discriminator
from ganllm.models.generator import Generator
from ganllm.models.reverse_prompt_model import ReversePromptModel
from ganllm.training.trainer import AdversarialTrainer
from ganllm.utils.helpers import configure_logging, get_device, set_seed


def parse_args(argv=None) -> TrainingConfig:
    """Parse command-line arguments into a :class:`TrainingConfig`."""
    parser = argparse.ArgumentParser(
        description="Train the Adversarial GRPO Refinement Framework.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ------------------------------------------------------------------ #
    # Expose every field of TrainingConfig as a CLI argument.
    # ------------------------------------------------------------------ #
    defaults = TrainingConfig()
    for f in dataclasses.fields(TrainingConfig):
        name = f"--{f.name}"
        default = getattr(defaults, f.name)
        if f.type is bool or f.type == "bool":
            parser.add_argument(name, action="store_true", default=default, help=f.metadata.get("help", ""))
        elif f.type == "List[str]" or (hasattr(f, "default_factory") and f.default_factory is list):
            parser.add_argument(name, nargs="*", default=default)
        else:
            ftype = f.type if callable(f.type) else None
            parser.add_argument(name, type=ftype, default=default)

    # Special handling for data_paths (nargs='+').
    parser.add_argument(
        "--data_paths",
        nargs="+",
        required=True,
        help="One or more paths to plain-text training files.",
    )

    args = parser.parse_args(argv)
    config = TrainingConfig(**{k: v for k, v in vars(args).items() if hasattr(TrainingConfig, k) or k in {f.name for f in dataclasses.fields(TrainingConfig)}})
    return config


def main(argv=None) -> None:
    configure_logging()
    logger = logging.getLogger(__name__)

    config = parse_args(argv)
    device = get_device(config.device)
    config.device = device

    set_seed(config.seed)
    logger.info("Device: %s", device)
    logger.info("Config: %s", config)

    # ------------------------------------------------------------------ #
    # Data
    # ------------------------------------------------------------------ #
    logger.info("Loading data from: %s", config.data_paths)
    full_dataset = TextDataset(config.data_paths, max_passages=None)
    train_ds, val_ds = split_dataset(full_dataset, config.train_split, config.seed)
    logger.info("Train passages: %d  |  Val passages: %d", len(train_ds), len(val_ds))

    # ------------------------------------------------------------------ #
    # Models
    # ------------------------------------------------------------------ #
    logger.info("Loading reverse-prompt model (LLM-E): %s", config.reverse_prompt_model_name)
    llm_e = ReversePromptModel(
        model_name=config.reverse_prompt_model_name,
        device=device,
    )

    logger.info("Loading generator (G_θ): %s", config.generator_model_name)
    generator = Generator(
        model_name=config.generator_model_name,
        device=device,
        max_new_tokens=config.generator_max_new_tokens,
    )

    logger.info("Loading discriminator backbone: %s", config.discriminator_backbone_name)
    discriminator = Discriminator(
        backbone_name=config.discriminator_backbone_name,
        device=device,
    )

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    trainer = AdversarialTrainer(
        config=config,
        generator=generator,
        discriminator=discriminator,
        reverse_prompt_model=llm_e,
        train_dataset=train_ds,
        val_dataset=val_ds,
    )
    trainer.train()


if __name__ == "__main__":
    main()

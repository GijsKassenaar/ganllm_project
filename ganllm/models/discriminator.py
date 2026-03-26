"""
Discriminator Model (D_φ).

The discriminator is a binary text classifier that learns to distinguish
*human-written* text (label 1) from *generator-produced* text (label 0).  Its
output probability ``P(human | text)`` is used as the adversarial reward signal
for the generator.

Architecture: a pre-trained encoder backbone (e.g. DistilBERT) with a single
linear classification head on top of the [CLS] representation.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class Discriminator(nn.Module):
    """Binary text classifier that distinguishes human from AI-generated text.

    Parameters
    ----------
    backbone_name:
        HuggingFace Hub identifier (or local path) of the encoder backbone.
    device:
        PyTorch device string.
    dropout:
        Dropout probability applied before the classification head.
    """

    def __init__(
        self,
        backbone_name: str,
        device: str = "cpu",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(backbone_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.backbone = AutoModel.from_pretrained(backbone_name)
        hidden_size: int = self.backbone.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

        self.to(device)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, texts: List[str]) -> torch.Tensor:
        """Compute P(human | text) for each text in the batch.

        Parameters
        ----------
        texts:
            List of strings to classify.

        Returns
        -------
        torch.Tensor
            Shape ``(N,)`` — sigmoid probability that each text is human-written.
        """
        encodings = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)

        outputs = self.backbone(**encodings)
        # Use the representation of the first token ([CLS] for BERT-like models,
        # or the last non-pad token for GPT-like models).
        cls_repr = outputs.last_hidden_state[:, 0, :]  # (N, H)
        logits = self.classifier(cls_repr).squeeze(-1)  # (N,)
        return torch.sigmoid(logits)

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        human_texts: List[str],
        fake_texts: List[str],
    ) -> torch.Tensor:
        """Binary cross-entropy loss on a mixed batch.

        Human texts are labelled **1**, generated texts are labelled **0**.

        Parameters
        ----------
        human_texts:
            Batch of reference (real) passages.
        fake_texts:
            Batch of generator-produced passages.

        Returns
        -------
        torch.Tensor
            Scalar BCE loss.
        """
        texts = human_texts + fake_texts
        labels = torch.cat(
            [
                torch.ones(len(human_texts), device=self.device),
                torch.zeros(len(fake_texts), device=self.device),
            ]
        )
        probs = self(texts)
        loss = nn.functional.binary_cross_entropy(probs, labels)
        return loss

    @torch.no_grad()
    def get_rewards(self, generated_texts: List[str]) -> torch.Tensor:
        """Return discriminator-based rewards for a batch of generated texts.

        The reward is ``P(human | text)`` — the higher the probability that the
        discriminator believes the text is human-written, the larger the reward.

        Parameters
        ----------
        generated_texts:
            Batch of texts produced by the generator.

        Returns
        -------
        torch.Tensor
            Shape ``(N,)`` — reward values in ``[0, 1]``.
        """
        return self(generated_texts)

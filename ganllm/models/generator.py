"""
Generator Model (G_θ).

A thin wrapper around a HuggingFace causal language model that exposes the
generation and log-probability computation needed by GRPO.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class Generator:
    """Causal language model wrapper used as the adversarial generator (G_θ).

    Parameters
    ----------
    model_name:
        HuggingFace Hub identifier (or local path) of the causal LM.
    device:
        PyTorch device string.
    max_new_tokens:
        Default number of tokens to generate when ``generate_texts`` is called
        without an explicit override.
    """

    def __init__(
        self,
        model_name: str,
        device: str = "cpu",
        max_new_tokens: int = 256,
    ) -> None:
        self.device = device
        self.max_new_tokens = max_new_tokens

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(device)

    # ------------------------------------------------------------------
    # Text generation
    # ------------------------------------------------------------------

    def generate_texts(
        self,
        prompts: List[str],
        max_new_tokens: Optional[int] = None,
        temperature: float = 1.0,
        do_sample: bool = True,
    ) -> List[str]:
        """Generate one completion per prompt.

        Parameters
        ----------
        prompts:
            Conditioning prompts produced by LLM-E.
        max_new_tokens:
            Override the instance default.
        temperature:
            Sampling temperature.
        do_sample:
            Whether to sample (``True``) or greedy-decode (``False``).

        Returns
        -------
        List[str]
            Generated texts, one per prompt.  The conditioning prompt is
            *not* included in the returned strings.
        """
        n_new = max_new_tokens or self.max_new_tokens
        encodings = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **encodings,
                max_new_tokens=n_new,
                do_sample=do_sample,
                temperature=temperature,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        input_len = encodings["input_ids"].shape[1]
        texts: List[str] = []
        for ids in output_ids:
            new_ids = ids[input_len:]
            texts.append(
                self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            )
        return texts

    # ------------------------------------------------------------------
    # Log-probability computation (needed by GRPO)
    # ------------------------------------------------------------------

    def compute_log_probs(
        self,
        prompts: List[str],
        continuations: List[str],
    ) -> torch.Tensor:
        """Compute the mean per-token log-probability of *continuations* given
        their corresponding *prompts* under the current model parameters.

        Parameters
        ----------
        prompts:
            The conditioning prompts.
        continuations:
            The generated continuations whose log-probability we want.

        Returns
        -------
        torch.Tensor
            Shape ``(N,)`` — mean log-probability per sequence.
        """
        full_texts = [p + " " + c for p, c in zip(prompts, continuations)]
        encodings = self.tokenizer(
            full_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)

        input_ids = encodings["input_ids"]
        attention_mask = encodings["attention_mask"]

        with torch.no_grad():
            # Encode only the prompt part to find the boundary.
            prompt_encodings = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self.device)
            prompt_lengths = attention_mask.new_tensor(
                [
                    prompt_encodings["attention_mask"][i].sum().item()
                    for i in range(len(prompts))
                ]
            )

        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # (N, T, V)

        # Shift so that token t predicts token t+1.
        shift_logits = logits[:, :-1, :]  # (N, T-1, V)
        shift_labels = input_ids[:, 1:]   # (N, T-1)

        log_probs = F.log_softmax(shift_logits, dim=-1)  # (N, T-1, V)
        token_log_probs = log_probs.gather(
            dim=-1, index=shift_labels.unsqueeze(-1)
        ).squeeze(-1)  # (N, T-1)

        # Mask out padding and prompt tokens; average only over continuation.
        batch_size = input_ids.shape[0]
        mean_log_probs = torch.zeros(batch_size, device=self.device)
        for i in range(batch_size):
            # Continuation tokens start at prompt_length (after the shift).
            start = max(0, int(prompt_lengths[i].item()) - 1)
            end_mask = attention_mask[i, 1:].bool()
            cont_mask = torch.zeros_like(end_mask)
            cont_mask[start:] = True
            mask = cont_mask & end_mask
            if mask.sum() > 0:
                mean_log_probs[i] = token_log_probs[i][mask].mean()
        return mean_log_probs

    # ------------------------------------------------------------------
    # Parameter access (for the optimiser)
    # ------------------------------------------------------------------

    def parameters(self):
        """Expose underlying model parameters for the optimizer."""
        return self.model.parameters()

    def train(self) -> None:
        """Set the underlying model to training mode."""
        self.model.train()

    def eval(self) -> None:
        """Set the underlying model to evaluation mode."""
        self.model.eval()

    def save_pretrained(self, path: str) -> None:
        """Save model weights and tokenizer to *path*."""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

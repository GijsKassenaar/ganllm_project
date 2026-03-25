"""
Reverse Prompt Model (LLM-E).

LLM-E is a *frozen* language model used to derive a conditioning prompt from a
piece of human-written text.  Given a reference passage, it generates a short
prompt that, when fed to the generator, should elicit stylistically similar
output.

The model is kept entirely frozen — no gradients are computed through it.
"""

from __future__ import annotations

from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class ReversePromptModel:
    """Frozen reverse-prompt encoder (LLM-E).

    Takes a human-written passage and generates a short conditioning *prompt*
    that can be used to guide the generator toward producing human-like text.

    Parameters
    ----------
    model_name:
        HuggingFace Hub identifier (or local path) of the causal LM to use.
    device:
        PyTorch device string.  Defaults to ``'cuda'`` if available.
    max_new_tokens:
        Maximum number of tokens generated as the conditioning prompt.
    prefix:
        Text prepended to every reference passage before encoding so that
        LLM-E understands the task it is being asked to perform.
    """

    def __init__(
        self,
        model_name: str,
        device: str = "cpu",
        max_new_tokens: int = 64,
        prefix: str = (
            "Summarise the following passage as a short writing prompt:\n\n"
        ),
    ) -> None:
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.prefix = prefix

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.eval()
        self.model.to(device)

        # Freeze all parameters — LLM-E is never updated.
        for param in self.model.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def generate_prompts(self, human_texts: List[str]) -> List[str]:
        """Generate conditioning prompts from a batch of human-written texts.

        Parameters
        ----------
        human_texts:
            A list of reference passages.

        Returns
        -------
        List[str]
            A list of short conditioning prompts, one per input passage.
        """
        input_texts = [self.prefix + t for t in human_texts]
        encodings = self.tokenizer(
            input_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)

        output_ids = self.model.generate(
            **encodings,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        # Decode only the *newly generated* tokens (strip the input prefix).
        input_len = encodings["input_ids"].shape[1]
        prompts: List[str] = []
        for ids in output_ids:
            new_ids = ids[input_len:]
            prompts.append(
                self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            )
        return prompts

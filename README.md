# ganllm_project — Adversarial GRPO Refinement Framework

A minimax adversarial training framework that fine-tunes a language model
(the **generator**, G_θ) to produce human-like text using
**Group Relative Policy Optimization (GRPO)**, guided by a frozen
**reverse-prompt model** (LLM-E) and a trainable **discriminator** (D_φ).

---

## Architecture overview

```
Human text corpus
      │
      ▼
┌──────────────┐   conditioning prompt   ┌─────────────────┐
│   LLM-E      │ ─────────────────────►  │  Generator G_θ  │
│ (frozen RPM) │                         │  (fine-tuned LM) │
└──────────────┘                         └────────┬────────┘
                                                  │ generated text
                                                  ▼
                                         ┌─────────────────┐
                                         │ Discriminator   │
                                         │     D_φ         │
                                         └────────┬────────┘
                                                  │ P(human | text)
                                         ┌────────┴────────┐
                                         │  GRPO reward    │
                                         │  + replay buf.  │
                                         └─────────────────┘
```

| Component | Role |
|---|---|
| **LLM-E** (Reverse Prompt Model) | Frozen causal LM; maps a human passage → short conditioning prompt |
| **G_θ** (Generator) | Trainable causal LM; conditioned on LLM-E prompts, updated with GRPO |
| **D_φ** (Discriminator) | Binary encoder classifier; distinguishes human from AI-generated text |
| **Replay Buffer** | Stores past experiences to reduce variance and prevent reward hacking |
| **GRPO** | Policy-gradient algorithm with group-relative advantages + KL penalty |

---

## Training loop

Each **adversarial round**:

1. Sample a mini-batch of human passages.
2. LLM-E generates conditioning prompts.
3. G_θ produces `group_size` completions per prompt.
4. **Discriminator phase**: update D_φ (BCE loss on human vs. generated).
5. **Generator phase**: compute GRPO advantages, mix with replay buffer,
   update G_θ.
6. Advance cosine LR schedules for both models.

---

## Installation

```bash
pip install -e .
```

---

## Quick start

```bash
python train.py \
    --data_paths data/articles.txt data/books.txt \
    --generator_model_name gpt2 \
    --reverse_prompt_model_name gpt2 \
    --discriminator_backbone_name distilbert-base-uncased \
    --num_adversarial_rounds 200 \
    --batch_size 4 \
    --grpo_group_size 8 \
    --output_dir checkpoints/run_001
```

All hyper-parameters are documented in `ganllm/config.py`.

---

## Running tests

```bash
pip install pytest
pytest tests/ -v
```

---

## Project structure

```
ganllm/
├── config.py                  # TrainingConfig dataclass
├── data/
│   └── dataset.py             # TextDataset + split utilities
├── models/
│   ├── reverse_prompt_model.py  # LLM-E (frozen)
│   ├── generator.py             # G_θ wrapper
│   └── discriminator.py         # D_φ binary classifier
├── training/
│   ├── grpo.py                  # Reward, advantage & GRPO loss functions
│   ├── replay_buffer.py         # Experience replay buffer
│   └── trainer.py               # AdversarialTrainer (main training loop)
└── utils/
    └── helpers.py               # seed, device, logging helpers
train.py                       # CLI entry point
tests/                         # pytest test suite
```


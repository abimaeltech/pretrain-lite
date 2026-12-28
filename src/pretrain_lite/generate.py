"""Autoregressive generation from a trained checkpoint."""

from __future__ import annotations

import torch

from pretrain_lite.checkpoint import load_checkpoint
from pretrain_lite.config import ModelConfig
from pretrain_lite.data import decode_bytes, encode_bytes
from pretrain_lite.model import TransformerLM


@torch.no_grad()
def generate_tokens(
    model: TransformerLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> torch.Tensor:
    """Generate ``max_new_tokens`` continuation ids. Greedy when temperature is 0."""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if prompt_ids.ndim == 1:
        prompt_ids = prompt_ids.unsqueeze(0)
    if prompt_ids.ndim != 2 or prompt_ids.size(0) != 1:
        raise ValueError("prompt_ids must have shape (seq,) or (1, seq)")
    if prompt_ids.size(1) == 0:
        raise ValueError("prompt_ids must contain at least one token")

    model.eval()
    ids = prompt_ids.to(dtype=torch.long)
    max_seq_len = model.config.max_seq_len

    for _ in range(max_new_tokens):
        context = ids[:, -max_seq_len:]
        logits, _ = model(context)
        next_logit = logits[:, -1, :]
        if temperature == 0.0:
            next_id = torch.argmax(next_logit, dim=-1, keepdim=True)
        else:
            scaled = next_logit / temperature
            if top_k is not None:
                if top_k <= 0:
                    raise ValueError("top_k must be positive")
                k = min(top_k, scaled.size(-1))
                values, _ = torch.topk(scaled, k)
                cutoff = values[:, -1].unsqueeze(-1)
                scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
            probs = torch.softmax(scaled, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        ids = torch.cat([ids, next_id], dim=1)
    return ids.squeeze(0)


def generate_from_checkpoint(
    checkpoint_path: str,
    prompt: str,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int | None = None,
    device: str = "cpu",
) -> str:
    if seed is not None:
        torch.manual_seed(seed)
    payload = load_checkpoint(checkpoint_path, map_location=device)
    config = ModelConfig.from_dict(payload["model_config"])
    model = TransformerLM(config)
    model.load_state_dict(payload["model"])
    model.to(device)
    prompt_ids = encode_bytes(prompt) if prompt else encode_bytes("\n")
    prompt_ids = prompt_ids.to(device)
    out_ids = generate_tokens(
        model,
        prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    return decode_bytes(out_ids)

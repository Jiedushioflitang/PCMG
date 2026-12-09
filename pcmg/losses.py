"""Loss functions for PCMG training."""
from __future__ import annotations
import torch
from torch import Tensor
import torch.nn.functional as F


def supervised_contrastive(embeddings: Tensor, labels: Tensor, temperature: float = 0.1) -> Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if len(labels) < 2:
        return embeddings.sum() * 0
    z = F.normalize(embeddings, dim=-1)
    logits = z @ z.T / temperature
    eye = torch.eye(len(labels), device=z.device, dtype=torch.bool)
    positives = (labels[:, None] == labels[None, :]) & ~eye
    logits = logits.masked_fill(eye, -torch.inf)
    log_den = torch.logsumexp(logits, dim=1)
    counts = positives.sum(1)
    valid = counts > 0
    if not valid.any():
        return embeddings.sum() * 0
    log_prob = logits - log_den[:, None]
    positive_log_prob = torch.where(positives, log_prob, torch.zeros_like(log_prob)).sum(1)
    return -(positive_log_prob[valid] / counts[valid]).mean()

"""Line tagger: a code encoder, mean-pooled per line, with a multi-label line head and a file head."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class LineTagger(nn.Module):
    def __init__(self, encoder: nn.Module, hidden: int, n_labels: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.line_head = nn.Linear(hidden, n_labels)
        self.file_attn = nn.Linear(hidden, 1)
        self.file_head = nn.Linear(hidden, 1)

    @classmethod
    def from_pretrained(cls, name: str, n_labels: int, **kw: Any) -> LineTagger:
        from transformers import AutoModel

        enc = AutoModel.from_pretrained(name)
        return cls(enc, enc.config.hidden_size, n_labels, **kw)

    @classmethod
    def from_config(cls, config: Any, n_labels: int, **kw: Any) -> LineTagger:
        from transformers import AutoModel

        enc = AutoModel.from_config(config)
        return cls(enc, config.hidden_size, n_labels, **kw)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        line_ids: torch.Tensor,
        n_lines: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hs = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        b, _t, h = hs.shape
        n = int(n_lines.max().item()) if n_lines.numel() else 0
        n = max(n, 1)
        valid_tok = (line_ids >= 0).to(hs.dtype)
        idx = line_ids.clamp(min=0)
        sums = hs.new_zeros((b, n, h)).scatter_add_(
            1, idx.unsqueeze(-1).expand(-1, -1, h), hs * valid_tok.unsqueeze(-1)
        )
        counts = hs.new_zeros((b, n)).scatter_add_(1, idx, valid_tok).clamp(min=1.0)
        lines = sums / counts.unsqueeze(-1)
        line_valid = torch.arange(n, device=hs.device)[None, :] < n_lines[:, None]
        line_logits = self.line_head(self.dropout(lines))
        # Under autocast the linear layer returns bf16 while hs may be fp32: mask and softmax in
        # fp32 so the fill value fits the tensor it is written into.
        attn = self.file_attn(lines).squeeze(-1).float()
        attn = attn.masked_fill(~line_valid, torch.finfo(attn.dtype).min)
        weights = torch.softmax(attn, dim=-1).unsqueeze(-1)
        file_logit = self.file_head((weights * lines.float()).sum(1)).squeeze(-1)
        return line_logits, file_logit, line_valid


def loss_fn(
    line_logits: torch.Tensor,
    file_logit: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    file_target: torch.Tensor,
    pos_weight: torch.Tensor,
    file_coef: float = 0.2,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    n = line_logits.shape[1]
    labels, weights = labels[:, :n], weights[:, :n]
    per = nn.functional.binary_cross_entropy_with_logits(
        line_logits.float(), labels, pos_weight=pos_weight, reduction="none"
    )
    line_loss = (per * weights).sum() / weights.sum().clamp(min=1.0)
    file_loss = nn.functional.binary_cross_entropy_with_logits(file_logit.float(), file_target)
    total = line_loss + file_coef * file_loss
    # Detached tensors, not floats: converting every step would sync the GPU every step.
    return total, {"line_loss": line_loss.detach(), "file_loss": file_loss.detach()}

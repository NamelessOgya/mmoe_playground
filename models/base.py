from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class ModelOutput:
    """Standardized output for all Two-Tower MTL models."""

    logits: torch.Tensor  # (B, num_tasks)
    gate_weights: dict[str, torch.Tensor] = field(default_factory=dict)
    # Primary key "main" has shape (B, num_tasks, num_routed_experts)
    aux_loss: torch.Tensor | None = None


class BaseMTLTwoTower(nn.Module):
    """Base class for Two-Tower multi-task models with gate weight instrumentation."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_topics: int,
        num_tasks: int,
        embed_dim: int = 32,
        tower_dim: int = 32,
    ) -> None:
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.num_topics = num_topics
        self.num_tasks = num_tasks
        self.embed_dim = embed_dim
        self.tower_dim = tower_dim
        self.task_bias = nn.Parameter(torch.zeros(num_tasks))

    def _compute_two_tower_logits(
        self,
        user_task_repr: torch.Tensor,
        item_repr: torch.Tensor,
    ) -> torch.Tensor:
        """Compute scaled dot-product logits between User and Item towers.

        Args:
            user_task_repr: (B, T, D)
            item_repr: (B, D) or (B, T, D)
        Returns:
            logits: (B, T)
        """
        if item_repr.dim() == 2:
            # Shared item tower vector broadcast across tasks
            logits = torch.einsum("btd,bd->bt", user_task_repr, item_repr)
        else:
            logits = torch.einsum("btd,btd->bt", user_task_repr, item_repr)
        scale = self.tower_dim ** -0.5
        return logits * scale + self.task_bias

    def forward(
        self,
        user_id: torch.Tensor,
        item_id: torch.Tensor,
        topic_id: torch.Tensor,
    ) -> ModelOutput:
        raise NotImplementedError

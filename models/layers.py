from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExpertMLP(nn.Module):
    """Standard MLP expert, with optional BatchNorm + Swish (HoME)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        use_bn_swish: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim)]
        if use_bn_swish:
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.SiLU())
        else:
            layers.append(nn.ReLU())
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, out_dim))
        if use_bn_swish:
            layers.append(nn.BatchNorm1d(out_dim))
            layers.append(nn.SiLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SoftmaxGate(nn.Module):
    """Linear + Softmax gate with optional Expert Dropout (YouTube Multitask)."""

    def __init__(
        self,
        in_dim: int,
        num_experts: int,
        expert_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, num_experts)
        self.expert_dropout = expert_dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.linear(x), dim=-1)
        if self.training and self.expert_dropout > 0.0:
            # Drop entire expert weights with prob p and renormalize
            keep_mask = (torch.rand_like(weights) >= self.expert_dropout).float()
            # Avoid all-zero rows
            all_zero = keep_mask.sum(dim=-1, keepdim=True) == 0
            keep_mask = torch.where(all_zero, torch.ones_like(keep_mask), keep_mask)
            weights = weights * keep_mask
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)
        return weights


class HardConcreteRouting(nn.Module):
    """Hard Concrete stochastic routing with L0 regularization (SNR, 2019).

    Produces soft binary gates z in [0, 1] of shape (num_out, num_in) for routing
    between modular sub-network layers.
    """

    def __init__(
        self,
        num_out: int,
        num_in: int,
        temperature: float = 0.5,
        gamma: float = -0.1,
        zeta: float = 1.1,
        init_log_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_out = num_out
        self.num_in = num_in
        self.temperature = temperature
        self.gamma = gamma
        self.zeta = zeta
        self.log_alpha = nn.Parameter(
            torch.full((num_out, num_in), init_log_alpha)
            + 0.1 * torch.randn(num_out, num_in)
        )

    def sample_gates(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training:
            u = torch.rand_like(self.log_alpha).clamp(1e-6, 1.0 - 1e-6)
            s = torch.sigmoid((torch.log(u) - torch.log(1.0 - u) + self.log_alpha) / self.temperature)
        else:
            s = torch.sigmoid(self.log_alpha)
        s_bar = s * (self.zeta - self.gamma) + self.gamma
        z = s_bar.clamp(0.0, 1.0)

        # Expected L0 norm (probability of gate > 0)
        offset = self.temperature * math.log(-self.gamma / self.zeta)
        l0_penalty = torch.sigmoid(self.log_alpha - offset).mean()
        return z, l0_penalty


class SmoothStep(nn.Module):
    """Cubic S-shaped smooth-step activation from DSelect-k (NeurIPS 2021)."""

    def __init__(self, gamma: float = 1.0) -> None:
        super().__init__()
        self.gamma = gamma

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.gamma / 2.0
        scaled = x / self.gamma
        mid = -2.0 * (scaled**3) + 1.5 * scaled + 0.5
        return torch.where(
            x <= -half,
            torch.zeros_like(x),
            torch.where(x >= half, torch.ones_like(x), mid),
        )


class DSelectKGate(nn.Module):
    """Differentiable Top-k sparse gate via binary encoding + smooth-step (DSelect-k, 2021)."""

    def __init__(
        self,
        in_dim: int,
        num_experts: int,
        num_nonzero: int = 2,
        gamma: float = 1.0,
    ) -> None:
        super().__init__()
        if num_experts < 2 or (num_experts & (num_experts - 1)) != 0:
            raise ValueError(
                f"DSelectKGate requires num_experts to be a power of 2 >= 2 (got {num_experts})."
            )
        self.num_experts = num_experts
        self.num_nonzero = min(num_nonzero, num_experts)
        self.num_bits = int(math.log2(num_experts))
        self.smooth_step = SmoothStep(gamma=gamma)

        # Selector logits for each of the k nonzero slots -> binary code bits
        self.z_proj = nn.Linear(in_dim, self.num_nonzero * self.num_bits)
        # Weighting logits across the k selected slots
        self.alpha_proj = nn.Linear(in_dim, self.num_nonzero)

        # Precompute binary representation matrix of shape (num_experts, num_bits)
        bits = []
        for idx in range(num_experts):
            bits.append([(idx >> b) & 1 for b in range(self.num_bits)])
        self.register_buffer("binary_codes", torch.tensor(bits, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = x.shape[0]
        z_logits = self.z_proj(x).view(bsz, self.num_nonzero, self.num_bits)
        s = self.smooth_step(z_logits)  # (B, k, bits) in [0, 1]

        # Single-expert selector probabilities: prod over bits
        # codes: (1, 1, E, bits), s: (B, k, 1, bits)
        codes = self.binary_codes.view(1, 1, self.num_experts, self.num_bits)
        s_exp = s.unsqueeze(2)
        bit_match = codes * s_exp + (1.0 - codes) * (1.0 - s_exp)
        selector_weights = bit_match.prod(dim=-1)  # (B, k, E)

        slot_weights = F.softmax(self.alpha_proj(x), dim=-1)  # (B, k)
        expert_weights = torch.einsum("bk,bke->be", slot_weights, selector_weights)  # (B, E)

        # Mild entropy regularization on selectors to encourage crisp binary selection
        eps = 1e-7
        selector_entropy = -(
            selector_weights.clamp(min=eps) * torch.log(selector_weights.clamp(min=eps))
        ).sum(dim=-1).mean()
        return expert_weights, selector_entropy


class LoRAFeatureGate(nn.Module):
    """Low-rank input feature scaling gate inspired by HoME (2024/2025)."""

    def __init__(self, dim: int, rank: int = 8) -> None:
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Centered around 1.0 via 2 * sigmoid(0) = 1.0
        scale = 2.0 * torch.sigmoid(self.up(self.down(x)))
        return x * scale

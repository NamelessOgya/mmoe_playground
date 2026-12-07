from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseMTLTwoTower, ModelOutput
from .layers import (
    DSelectKGate,
    ExpertMLP,
    HardConcreteRouting,
    LoRAFeatureGate,
    SoftmaxGate,
)


def _build_shared_item_tower(
    num_items: int,
    num_topics: int,
    embed_dim: int,
    tower_dim: int,
    use_bn_swish: bool = False,
) -> tuple[nn.Embedding, nn.Embedding, nn.Module]:
    item_emb = nn.Embedding(num_items, embed_dim)
    topic_emb = nn.Embedding(num_topics, embed_dim)
    nn.init.normal_(item_emb.weight, std=0.05)
    nn.init.normal_(topic_emb.weight, std=0.05)
    mlp = ExpertMLP(
        in_dim=embed_dim * 2,
        hidden_dim=tower_dim * 2,
        out_dim=tower_dim,
        use_bn_swish=use_bn_swish,
    )
    return item_emb, topic_emb, mlp


class SharedBottomTwoTower(BaseMTLTwoTower):
    """0. Baseline: Shared-Bottom Two-Tower (no MoE)."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_topics: int,
        num_tasks: int,
        embed_dim: int = 32,
        tower_dim: int = 32,
        hidden_dim: int = 64,
        **_: object,
    ) -> None:
        super().__init__(num_users, num_items, num_topics, num_tasks, embed_dim, tower_dim)
        self.user_emb = nn.Embedding(num_users, embed_dim)
        nn.init.normal_(self.user_emb.weight, std=0.05)
        self.shared_bottom = ExpertMLP(embed_dim, hidden_dim, tower_dim)
        self.task_towers = nn.ModuleList(
            [nn.Linear(tower_dim, tower_dim) for _ in range(num_tasks)]
        )
        self.item_emb, self.topic_emb, self.item_mlp = _build_shared_item_tower(
            num_items, num_topics, embed_dim, tower_dim
        )

    def forward(
        self, user_id: torch.Tensor, item_id: torch.Tensor, topic_id: torch.Tensor
    ) -> ModelOutput:
        u_shared = self.shared_bottom(self.user_emb(user_id))
        u_tasks = torch.stack([head(u_shared) for head in self.task_towers], dim=1)  # (B, T, D)
        i_in = torch.cat([self.item_emb(item_id), self.topic_emb(topic_id)], dim=-1)
        i_repr = self.item_mlp(i_in)
        logits = self._compute_two_tower_logits(u_tasks, i_repr)
        return ModelOutput(logits=logits, gate_weights={})


class MMoETwoTower(BaseMTLTwoTower):
    """1. MMoE (2018): Multi-gate Mixture-of-Experts in the User Tower."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_topics: int,
        num_tasks: int,
        embed_dim: int = 32,
        tower_dim: int = 32,
        hidden_dim: int = 64,
        num_experts: int = 8,
        **_: object,
    ) -> None:
        super().__init__(num_users, num_items, num_topics, num_tasks, embed_dim, tower_dim)
        self.num_experts = num_experts
        self.user_emb = nn.Embedding(num_users, embed_dim)
        nn.init.normal_(self.user_emb.weight, std=0.05)

        self.experts = nn.ModuleList(
            [ExpertMLP(embed_dim, hidden_dim, tower_dim) for _ in range(num_experts)]
        )
        self.gates = nn.ModuleList(
            [SoftmaxGate(embed_dim, num_experts) for _ in range(num_tasks)]
        )
        self.item_emb, self.topic_emb, self.item_mlp = _build_shared_item_tower(
            num_items, num_topics, embed_dim, tower_dim
        )

    def forward(
        self, user_id: torch.Tensor, item_id: torch.Tensor, topic_id: torch.Tensor
    ) -> ModelOutput:
        u_in = self.user_emb(user_id)
        expert_outs = torch.stack([exp(u_in) for exp in self.experts], dim=1)  # (B, E, D)
        gate_w = torch.stack([g(u_in) for g in self.gates], dim=1)  # (B, T, E)
        u_tasks = torch.einsum("bte,bed->btd", gate_w, expert_outs)

        i_in = torch.cat([self.item_emb(item_id), self.topic_emb(topic_id)], dim=-1)
        i_repr = self.item_mlp(i_in)
        logits = self._compute_two_tower_logits(u_tasks, i_repr)
        return ModelOutput(logits=logits, gate_weights={"main": gate_w})


class SNRTwoTower(BaseMTLTwoTower):
    """2. SNR (2019): Multi-layer Sub-Network Routing with Hard Concrete + L0 regularization."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_topics: int,
        num_tasks: int,
        embed_dim: int = 32,
        tower_dim: int = 32,
        hidden_dim: int = 64,
        num_experts: int = 8,
        l0_weight: float = 1e-3,
        **_: object,
    ) -> None:
        super().__init__(num_users, num_items, num_topics, num_tasks, embed_dim, tower_dim)
        self.num_experts = num_experts
        self.l0_weight = l0_weight
        self.user_emb = nn.Embedding(num_users, embed_dim)
        nn.init.normal_(self.user_emb.weight, std=0.05)

        # 2-layer modular sub-networks
        self.layer1_experts = nn.ModuleList(
            [ExpertMLP(embed_dim, hidden_dim, tower_dim) for _ in range(num_experts)]
        )
        self.layer2_experts = nn.ModuleList(
            [ExpertMLP(tower_dim, hidden_dim, tower_dim) for _ in range(num_experts)]
        )
        # Hard Concrete stochastic routing between layer1 -> layer2 and layer2 -> tasks
        self.route_1_to_2 = HardConcreteRouting(num_out=num_experts, num_in=num_experts)
        self.route_2_to_task = HardConcreteRouting(num_out=num_tasks, num_in=num_experts)

        self.item_emb, self.topic_emb, self.item_mlp = _build_shared_item_tower(
            num_items, num_topics, embed_dim, tower_dim
        )

    def forward(
        self, user_id: torch.Tensor, item_id: torch.Tensor, topic_id: torch.Tensor
    ) -> ModelOutput:
        u_in = self.user_emb(user_id)
        h1 = torch.stack([exp(u_in) for exp in self.layer1_experts], dim=1)  # (B, E, D)

        z12, l0_1 = self.route_1_to_2.sample_gates()  # (E, E)
        w12 = z12 / (z12.sum(dim=-1, keepdim=True) + 1e-6)
        l2_inputs = torch.einsum("oe,bed->bod", w12, h1)  # (B, E, D)
        h2 = torch.stack(
            [self.layer2_experts[j](l2_inputs[:, j, :]) for j in range(self.num_experts)], dim=1
        )  # (B, E, D)

        z2t, l0_2 = self.route_2_to_task.sample_gates()  # (T, E)
        w2t = z2t / (z2t.sum(dim=-1, keepdim=True) + 1e-6)
        u_tasks = torch.einsum("te,bed->btd", w2t, h2)  # (B, T, D)

        bsz = user_id.shape[0]
        gate_main = w2t.unsqueeze(0).expand(bsz, -1, -1)  # (B, T, E)
        aux_loss = self.l0_weight * (l0_1 + l0_2)

        i_in = torch.cat([self.item_emb(item_id), self.topic_emb(topic_id)], dim=-1)
        i_repr = self.item_mlp(i_in)
        logits = self._compute_two_tower_logits(u_tasks, i_repr)
        return ModelOutput(
            logits=logits,
            gate_weights={"main": gate_main},
            aux_loss=aux_loss,
        )


class YouTubeMMoETwoTower(BaseMTLTwoTower):
    """3. YouTube Multitask (2019): Shared hidden layer + MMoE on top + 10% Expert Dropout."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_topics: int,
        num_tasks: int,
        embed_dim: int = 32,
        tower_dim: int = 32,
        hidden_dim: int = 64,
        num_experts: int = 8,
        expert_dropout: float = 0.1,
        **_: object,
    ) -> None:
        super().__init__(num_users, num_items, num_topics, num_tasks, embed_dim, tower_dim)
        self.user_emb = nn.Embedding(num_users, embed_dim)
        nn.init.normal_(self.user_emb.weight, std=0.05)

        # Shared hidden layer placed below MMoE
        self.shared_hidden = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
        )
        self.experts = nn.ModuleList(
            [ExpertMLP(hidden_dim, hidden_dim, tower_dim) for _ in range(num_experts)]
        )
        self.gates = nn.ModuleList(
            [
                SoftmaxGate(hidden_dim, num_experts, expert_dropout=expert_dropout)
                for _ in range(num_tasks)
            ]
        )
        self.item_emb, self.topic_emb, self.item_mlp = _build_shared_item_tower(
            num_items, num_topics, embed_dim, tower_dim
        )

    def forward(
        self, user_id: torch.Tensor, item_id: torch.Tensor, topic_id: torch.Tensor
    ) -> ModelOutput:
        h = self.shared_hidden(self.user_emb(user_id))
        expert_outs = torch.stack([exp(h) for exp in self.experts], dim=1)  # (B, E, D)
        gate_w = torch.stack([g(h) for g in self.gates], dim=1)  # (B, T, E)
        u_tasks = torch.einsum("bte,bed->btd", gate_w, expert_outs)

        i_in = torch.cat([self.item_emb(item_id), self.topic_emb(topic_id)], dim=-1)
        i_repr = self.item_mlp(i_in)
        logits = self._compute_two_tower_logits(u_tasks, i_repr)
        return ModelOutput(logits=logits, gate_weights={"main": gate_w})


class _CGCLayer(nn.Module):
    """Single Customized Gate Control (CGC) extraction layer for PLE."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_tasks: int,
        num_spec_experts: int,
        num_shared_experts: int,
        is_last: bool = False,
    ) -> None:
        super().__init__()
        self.num_tasks = num_tasks
        self.num_spec = num_spec_experts
        self.num_shared = num_shared_experts
        self.is_last = is_last

        self.spec_experts = nn.ModuleList(
            [
                nn.ModuleList(
                    [ExpertMLP(in_dim, hidden_dim, out_dim) for _ in range(num_spec_experts)]
                )
                for _ in range(num_tasks)
            ]
        )
        self.shared_experts = nn.ModuleList(
            [ExpertMLP(in_dim, hidden_dim, out_dim) for _ in range(num_shared_experts)]
        )
        self.task_gates = nn.ModuleList(
            [SoftmaxGate(in_dim, num_spec_experts + num_shared_experts) for _ in range(num_tasks)]
        )
        if not is_last:
            total_experts = num_tasks * num_spec_experts + num_shared_experts
            self.shared_gate = SoftmaxGate(in_dim, total_experts)

    def forward(
        self,
        task_inputs: list[torch.Tensor],
        shared_input: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None, torch.Tensor]:
        bsz = shared_input.shape[0]
        shared_outs = [exp(shared_input) for exp in self.shared_experts]  # list of (B, D)
        spec_outs_all: list[list[torch.Tensor]] = [
            [exp(task_inputs[t]) for exp in self.spec_experts[t]] for t in range(self.num_tasks)
        ]

        total_experts = self.num_tasks * self.num_spec + self.num_shared
        full_gate = shared_input.new_zeros((bsz, self.num_tasks, total_experts))
        task_outputs: list[torch.Tensor] = []

        for t in range(self.num_tasks):
            candidates = torch.stack(spec_outs_all[t] + shared_outs, dim=1)  # (B, E_s+E_sh, D)
            g_t = self.task_gates[t](task_inputs[t])  # (B, E_s+E_sh)
            task_outputs.append(torch.einsum("be,bed->bd", g_t, candidates))

            # Place into global expert index space: [spec_0 | ... | spec_{T-1} | shared]
            start = t * self.num_spec
            full_gate[:, t, start : start + self.num_spec] = g_t[:, : self.num_spec]
            full_gate[:, t, self.num_tasks * self.num_spec :] = g_t[:, self.num_spec :]

        shared_output = None
        if not self.is_last:
            all_outs = [out for t_outs in spec_outs_all for out in t_outs] + shared_outs
            all_stack = torch.stack(all_outs, dim=1)  # (B, total_E, D)
            g_sh = self.shared_gate(shared_input)
            shared_output = torch.einsum("be,bed->bd", g_sh, all_stack)

        return task_outputs, shared_output, full_gate


class PLETwoTower(BaseMTLTwoTower):
    """4. PLE / CGC (2020): Progressive Layered Extraction with explicit shared + task-specific experts."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_topics: int,
        num_tasks: int,
        embed_dim: int = 32,
        tower_dim: int = 32,
        hidden_dim: int = 64,
        num_spec_experts: int = 2,
        num_shared_experts: int = 2,
        num_layers: int = 2,
        **_: object,
    ) -> None:
        super().__init__(num_users, num_items, num_topics, num_tasks, embed_dim, tower_dim)
        self.user_emb = nn.Embedding(num_users, embed_dim)
        nn.init.normal_(self.user_emb.weight, std=0.05)

        layers = []
        for idx in range(num_layers):
            in_d = embed_dim if idx == 0 else tower_dim
            layers.append(
                _CGCLayer(
                    in_dim=in_d,
                    hidden_dim=hidden_dim,
                    out_dim=tower_dim,
                    num_tasks=num_tasks,
                    num_spec_experts=num_spec_experts,
                    num_shared_experts=num_shared_experts,
                    is_last=(idx == num_layers - 1),
                )
            )
        self.cgc_layers = nn.ModuleList(layers)
        self.item_emb, self.topic_emb, self.item_mlp = _build_shared_item_tower(
            num_items, num_topics, embed_dim, tower_dim
        )

    def forward(
        self, user_id: torch.Tensor, item_id: torch.Tensor, topic_id: torch.Tensor
    ) -> ModelOutput:
        u_in = self.user_emb(user_id)
        task_inputs = [u_in for _ in range(self.num_tasks)]
        shared_input = u_in
        gate_dict: dict[str, torch.Tensor] = {}

        for idx, layer in enumerate(self.cgc_layers):
            task_inputs, shared_out, full_gate = layer(task_inputs, shared_input)
            gate_dict[f"layer{idx}"] = full_gate
            if shared_out is not None:
                shared_input = shared_out

        gate_dict["main"] = gate_dict[f"layer{len(self.cgc_layers) - 1}"]
        u_tasks = torch.stack(task_inputs, dim=1)  # (B, T, D)

        i_in = torch.cat([self.item_emb(item_id), self.topic_emb(topic_id)], dim=-1)
        i_repr = self.item_mlp(i_in)
        logits = self._compute_two_tower_logits(u_tasks, i_repr)
        return ModelOutput(logits=logits, gate_weights=gate_dict)


class DSelectKTwoTower(BaseMTLTwoTower):
    """5. DSelect-k (2021): Differentiable sparse Top-k expert selection via binary encoding + smooth-step."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_topics: int,
        num_tasks: int,
        embed_dim: int = 32,
        tower_dim: int = 32,
        hidden_dim: int = 64,
        num_experts: int = 8,
        num_nonzero: int = 2,
        entropy_reg: float = 1e-3,
        **_: object,
    ) -> None:
        super().__init__(num_users, num_items, num_topics, num_tasks, embed_dim, tower_dim)
        self.entropy_reg = entropy_reg
        self.user_emb = nn.Embedding(num_users, embed_dim)
        nn.init.normal_(self.user_emb.weight, std=0.05)

        self.experts = nn.ModuleList(
            [ExpertMLP(embed_dim, hidden_dim, tower_dim) for _ in range(num_experts)]
        )
        self.gates = nn.ModuleList(
            [DSelectKGate(embed_dim, num_experts, num_nonzero=num_nonzero) for _ in range(num_tasks)]
        )
        self.item_emb, self.topic_emb, self.item_mlp = _build_shared_item_tower(
            num_items, num_topics, embed_dim, tower_dim
        )

    def forward(
        self, user_id: torch.Tensor, item_id: torch.Tensor, topic_id: torch.Tensor
    ) -> ModelOutput:
        u_in = self.user_emb(user_id)
        expert_outs = torch.stack([exp(u_in) for exp in self.experts], dim=1)  # (B, E, D)

        gate_list = []
        entropies = []
        for gate in self.gates:
            w_t, ent_t = gate(u_in)
            gate_list.append(w_t)
            entropies.append(ent_t)
        gate_w = torch.stack(gate_list, dim=1)  # (B, T, E)
        u_tasks = torch.einsum("bte,bed->btd", gate_w, expert_outs)
        aux_loss = self.entropy_reg * torch.stack(entropies).mean()

        i_in = torch.cat([self.item_emb(item_id), self.topic_emb(topic_id)], dim=-1)
        i_repr = self.item_mlp(i_in)
        logits = self._compute_two_tower_logits(u_tasks, i_repr)
        return ModelOutput(logits=logits, gate_weights={"main": gate_w}, aux_loss=aux_loss)


class MVKETwoTower(BaseMTLTwoTower):
    """6. MVKE (2022): Two-Tower User Tower with Virtual Kernel Experts (VKE) + Tag-driven VKG."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_topics: int,
        num_tasks: int,
        embed_dim: int = 32,
        tower_dim: int = 32,
        hidden_dim: int = 64,
        num_experts: int = 8,
        **_: object,
    ) -> None:
        super().__init__(num_users, num_items, num_topics, num_tasks, embed_dim, tower_dim)
        self.num_experts = num_experts
        self.user_emb = nn.Embedding(num_users, embed_dim)
        nn.init.normal_(self.user_emb.weight, std=0.05)

        # Virtual Kernel per expert (learnable kernel vector conditioning each VKE)
        self.virtual_kernels = nn.Parameter(torch.randn(num_experts, embed_dim) * 0.05)
        self.vke_experts = nn.ModuleList(
            [ExpertMLP(embed_dim * 2, hidden_dim, tower_dim) for _ in range(num_experts)]
        )
        # Task-specific Virtual Kernel Gate (VKG) driven by Tag (topic_id) embedding + user
        self.vkg_topic_proj = nn.ModuleList(
            [nn.Linear(embed_dim, embed_dim) for _ in range(num_tasks)]
        )
        self.item_emb, self.topic_emb, self.item_mlp = _build_shared_item_tower(
            num_items, num_topics, embed_dim, tower_dim
        )

    def forward(
        self, user_id: torch.Tensor, item_id: torch.Tensor, topic_id: torch.Tensor
    ) -> ModelOutput:
        u_in = self.user_emb(user_id)  # (B, D_e)
        bsz = u_in.shape[0]

        vke_outs = []
        for idx, exp in enumerate(self.vke_experts):
            vk = self.virtual_kernels[idx].unsqueeze(0).expand(bsz, -1)
            vke_outs.append(exp(torch.cat([u_in, vk], dim=-1)))
        expert_outs = torch.stack(vke_outs, dim=1)  # (B, E, D)

        # Tag (topic) embedding queries the virtual kernels for each task
        t_emb = self.topic_emb(topic_id)  # (B, D_e)
        gate_list = []
        scale = self.embed_dim ** -0.5
        for t in range(self.num_tasks):
            q_t = self.vkg_topic_proj[t](t_emb)  # (B, D_e)
            attn_logits = torch.einsum("bd,ed->be", q_t, self.virtual_kernels) * scale
            gate_list.append(F.softmax(attn_logits, dim=-1))
        gate_w = torch.stack(gate_list, dim=1)  # (B, T, E)

        u_tasks = torch.einsum("bte,bed->btd", gate_w, expert_outs)
        i_in = torch.cat([self.item_emb(item_id), t_emb], dim=-1)
        i_repr = self.item_mlp(i_in)
        logits = self._compute_two_tower_logits(u_tasks, i_repr)
        return ModelOutput(logits=logits, gate_weights={"main": gate_w})


class AdaTTTwoTower(BaseMTLTwoTower):
    """7. AdaTT (2023): All-Expert adaptive task-to-task fusion + native task-specific residual."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_topics: int,
        num_tasks: int,
        embed_dim: int = 32,
        tower_dim: int = 32,
        hidden_dim: int = 64,
        num_spec_experts: int = 2,
        num_shared_experts: int = 2,
        **_: object,
    ) -> None:
        super().__init__(num_users, num_items, num_topics, num_tasks, embed_dim, tower_dim)
        self.num_spec = num_spec_experts
        self.num_shared = num_shared_experts
        self.user_emb = nn.Embedding(num_users, embed_dim)
        nn.init.normal_(self.user_emb.weight, std=0.05)

        total_experts = num_tasks * num_spec_experts + num_shared_experts
        self.spec_experts = nn.ModuleList(
            [
                nn.ModuleList(
                    [ExpertMLP(embed_dim, hidden_dim, tower_dim) for _ in range(num_spec_experts)]
                )
                for _ in range(num_tasks)
            ]
        )
        self.shared_experts = nn.ModuleList(
            [ExpertMLP(embed_dim, hidden_dim, tower_dim) for _ in range(num_shared_experts)]
        )
        # All-Expert gate directly fuses ALL tasks' specific experts + shared experts
        self.all_expert_gates = nn.ModuleList(
            [SoftmaxGate(embed_dim, total_experts) for _ in range(num_tasks)]
        )
        # Native residual weight over own task-specific experts
        self.native_weights = nn.ParameterList(
            [nn.Parameter(torch.ones(num_spec_experts) / num_spec_experts) for _ in range(num_tasks)]
        )
        self.item_emb, self.topic_emb, self.item_mlp = _build_shared_item_tower(
            num_items, num_topics, embed_dim, tower_dim
        )

    def forward(
        self, user_id: torch.Tensor, item_id: torch.Tensor, topic_id: torch.Tensor
    ) -> ModelOutput:
        u_in = self.user_emb(user_id)
        spec_outs = [
            torch.stack([exp(u_in) for exp in self.spec_experts[t]], dim=1)
            for t in range(self.num_tasks)
        ]  # list of (B, E_s, D)
        shared_outs = torch.stack([exp(u_in) for exp in self.shared_experts], dim=1)  # (B, E_sh, D)
        all_experts = torch.cat(spec_outs + [shared_outs], dim=1)  # (B, total_E, D)

        gate_w = torch.stack([g(u_in) for g in self.all_expert_gates], dim=1)  # (B, T, total_E)
        fused = torch.einsum("bte,bed->btd", gate_w, all_experts)

        # Add native task-specific residual to prevent self-task signal dilution
        native_list = []
        for t in range(self.num_tasks):
            nw = F.softmax(self.native_weights[t], dim=-1)
            native_list.append(torch.einsum("e,bed->bd", nw, spec_outs[t]))
        native_res = torch.stack(native_list, dim=1)
        u_tasks = fused + native_res

        i_in = torch.cat([self.item_emb(item_id), self.topic_emb(topic_id)], dim=-1)
        i_repr = self.item_mlp(i_in)
        logits = self._compute_two_tower_logits(u_tasks, i_repr)
        return ModelOutput(logits=logits, gate_weights={"main": gate_w})


class STEMTwoTower(BaseMTLTwoTower):
    """8. STEM (2024): Shared + Task-specific Embeddings with All-Forward / Task-specific-Backward (Stop-Gradient)."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_topics: int,
        num_tasks: int,
        embed_dim: int = 32,
        tower_dim: int = 32,
        hidden_dim: int = 64,
        num_spec_experts: int = 2,
        num_shared_experts: int = 2,
        **_: object,
    ) -> None:
        super().__init__(num_users, num_items, num_topics, num_tasks, embed_dim, tower_dim)
        self.num_spec = num_spec_experts
        self.num_shared = num_shared_experts

        # Shared + Task-specific Embedding Tables (both User and Item!)
        self.user_shared_emb = nn.Embedding(num_users, embed_dim)
        self.user_spec_embs = nn.ModuleList(
            [nn.Embedding(num_users, embed_dim) for _ in range(num_tasks)]
        )
        self.item_shared_emb = nn.Embedding(num_items, embed_dim)
        self.item_spec_embs = nn.ModuleList(
            [nn.Embedding(num_items, embed_dim) for _ in range(num_tasks)]
        )
        self.topic_emb = nn.Embedding(num_topics, embed_dim)
        for emb in [
            self.user_shared_emb,
            *self.user_spec_embs,
            self.item_shared_emb,
            *self.item_spec_embs,
            self.topic_emb,
        ]:
            nn.init.normal_(emb.weight, std=0.05)

        total_experts = num_tasks * num_spec_experts + num_shared_experts
        self.spec_experts = nn.ModuleList(
            [
                nn.ModuleList(
                    [ExpertMLP(embed_dim, hidden_dim, tower_dim) for _ in range(num_spec_experts)]
                )
                for _ in range(num_tasks)
            ]
        )
        self.shared_experts = nn.ModuleList(
            [ExpertMLP(embed_dim, hidden_dim, tower_dim) for _ in range(num_shared_experts)]
        )
        self.task_gates = nn.ModuleList(
            [SoftmaxGate(embed_dim * 2, total_experts) for _ in range(num_tasks)]
        )
        self.item_task_mlps = nn.ModuleList(
            [ExpertMLP(embed_dim * 3, hidden_dim, tower_dim) for _ in range(num_tasks)]
        )

    def forward(
        self, user_id: torch.Tensor, item_id: torch.Tensor, topic_id: torch.Tensor
    ) -> ModelOutput:
        u_sh = self.user_shared_emb(user_id)
        u_sp = [emb(user_id) for emb in self.user_spec_embs]

        shared_outs = torch.stack([exp(u_sh) for exp in self.shared_experts], dim=1)  # (B, E_sh, D)
        spec_outs = [
            torch.stack([exp(u_sp[t]) for exp in self.spec_experts[t]], dim=1)
            for t in range(self.num_tasks)
        ]  # list of (B, E_s, D)

        u_tasks_list = []
        gate_list = []
        for t in range(self.num_tasks):
            # All-Forward, Task-specific-Backward: Stop-Gradient on OTHER tasks' specific experts
            routed_blocks = []
            for j in range(self.num_tasks):
                routed_blocks.append(spec_outs[j] if j == t else spec_outs[j].detach())
            routed_blocks.append(shared_outs)
            all_for_t = torch.cat(routed_blocks, dim=1)  # (B, total_E, D)

            g_in = torch.cat([u_sp[t], u_sh], dim=-1)
            g_t = self.task_gates[t](g_in)  # (B, total_E)
            gate_list.append(g_t)
            u_tasks_list.append(torch.einsum("be,bed->bd", g_t, all_for_t))

        gate_w = torch.stack(gate_list, dim=1)  # (B, T, total_E)
        u_tasks = torch.stack(u_tasks_list, dim=1)  # (B, T, D)

        # Item tower also leverages shared + task-specific item embeddings
        i_sh = self.item_shared_emb(item_id)
        t_emb = self.topic_emb(topic_id)
        i_tasks = torch.stack(
            [
                self.item_task_mlps[t](
                    torch.cat([self.item_spec_embs[t](item_id), i_sh, t_emb], dim=-1)
                )
                for t in range(self.num_tasks)
            ],
            dim=1,
        )  # (B, T, D)
        logits = self._compute_two_tower_logits(u_tasks, i_tasks)
        return ModelOutput(logits=logits, gate_weights={"main": gate_w})


class HoMETwoTower(BaseMTLTwoTower):
    """9. HoME (2024/2025): BN+Swish Experts + Hierarchy Mask + LoRA Feature-gate + Self-gate."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_topics: int,
        num_tasks: int,
        embed_dim: int = 32,
        tower_dim: int = 32,
        hidden_dim: int = 64,
        num_spec_experts: int = 2,
        num_shared_experts: int = 2,
        task_groups: list[int] | None = None,
        lora_rank: int = 8,
        **_: object,
    ) -> None:
        super().__init__(num_users, num_items, num_topics, num_tasks, embed_dim, tower_dim)
        self.num_spec = num_spec_experts
        self.num_shared = num_shared_experts

        # Coarse category grouping for Hierarchy Mask (e.g. [0, 0, 1, 1] for 4 tasks; [0, 1] for 2 tasks)
        if task_groups is None:
            if num_tasks >= 4:
                half = num_tasks // 2
                task_groups = [0 if t < half else 1 for t in range(num_tasks)]
            else:
                task_groups = list(range(num_tasks))
        self.task_groups = task_groups

        self.user_emb = nn.Embedding(num_users, embed_dim)
        nn.init.normal_(self.user_emb.weight, std=0.05)

        # LoRA Feature-gate per task + shared
        self.shared_feat_gate = LoRAFeatureGate(embed_dim, rank=min(lora_rank, embed_dim))
        self.task_feat_gates = nn.ModuleList(
            [LoRAFeatureGate(embed_dim, rank=min(lora_rank, embed_dim)) for _ in range(num_tasks)]
        )

        # BN + Swish experts for output scale alignment
        self.spec_experts = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        ExpertMLP(embed_dim, hidden_dim, tower_dim, use_bn_swish=True)
                        for _ in range(num_spec_experts)
                    ]
                )
                for _ in range(num_tasks)
            ]
        )
        self.shared_experts = nn.ModuleList(
            [
                ExpertMLP(embed_dim, hidden_dim, tower_dim, use_bn_swish=True)
                for _ in range(num_shared_experts)
            ]
        )

        total_experts = num_tasks * num_spec_experts + num_shared_experts
        self.gate_linears = nn.ModuleList(
            [nn.Linear(embed_dim, total_experts) for _ in range(num_tasks)]
        )

        # Precompute binary Hierarchy Mask: (T, total_E)
        # Task t can attend to experts in its own coarse group + shared experts; other groups are masked out
        mask = torch.zeros((num_tasks, total_experts), dtype=torch.bool)
        for t in range(num_tasks):
            for j in range(num_tasks):
                if task_groups[j] == task_groups[t]:
                    start = j * num_spec_experts
                    mask[t, start : start + num_spec_experts] = True
            mask[t, num_tasks * num_spec_experts :] = True
        self.register_buffer("hierarchy_mask", mask)

        # Dynamic Self-gate (residual gating over own task-specific experts)
        self.self_gates = nn.ModuleList(
            [SoftmaxGate(embed_dim, num_spec_experts) for _ in range(num_tasks)]
        )
        self.self_gate_alpha = nn.ModuleList([nn.Linear(embed_dim, 1) for _ in range(num_tasks)])

        self.item_emb, self.topic_emb, self.item_mlp = _build_shared_item_tower(
            num_items, num_topics, embed_dim, tower_dim, use_bn_swish=True
        )

    def forward(
        self, user_id: torch.Tensor, item_id: torch.Tensor, topic_id: torch.Tensor
    ) -> ModelOutput:
        u_raw = self.user_emb(user_id)
        u_sh = self.shared_feat_gate(u_raw)
        u_sp = [self.task_feat_gates[t](u_raw) for t in range(self.num_tasks)]

        spec_outs = [
            torch.stack([exp(u_sp[t]) for exp in self.spec_experts[t]], dim=1)
            for t in range(self.num_tasks)
        ]
        shared_outs = torch.stack([exp(u_sh) for exp in self.shared_experts], dim=1)
        all_experts = torch.cat(spec_outs + [shared_outs], dim=1)  # (B, total_E, D)

        gate_list = []
        u_tasks_list = []
        for t in range(self.num_tasks):
            raw_logits = self.gate_linears[t](u_sp[t])
            masked_logits = raw_logits.masked_fill(~self.hierarchy_mask[t].unsqueeze(0), -1e9)
            g_t = F.softmax(masked_logits, dim=-1)
            gate_list.append(g_t)

            hier_out = torch.einsum("be,bed->bd", g_t, all_experts)
            # Dynamic Self-gate residual
            sg_w = self.self_gates[t](u_sp[t])
            self_repr = torch.einsum("be,bed->bd", sg_w, spec_outs[t])
            alpha = torch.sigmoid(self.self_gate_alpha[t](u_sp[t]))
            u_tasks_list.append(hier_out + alpha * self_repr)

        gate_w = torch.stack(gate_list, dim=1)  # (B, T, total_E)
        u_tasks = torch.stack(u_tasks_list, dim=1)  # (B, T, D)

        i_in = torch.cat([self.item_emb(item_id), self.topic_emb(topic_id)], dim=-1)
        i_repr = self.item_mlp(i_in)
        logits = self._compute_two_tower_logits(u_tasks, i_repr)
        return ModelOutput(logits=logits, gate_weights={"main": gate_w})

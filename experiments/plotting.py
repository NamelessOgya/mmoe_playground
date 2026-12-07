from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_gate_evolution(
    gate_history: np.ndarray,
    epochs: list[int],
    val_aucs: list[float],
    jsds: list[float],
    entropies: list[float],
    model_name: str,
    dataset_name: str,
    out_path: str | Path,
) -> None:
    """Plot per-task softmax gate weight trajectories, final heatmap, and differentiation curves.

    Args:
        gate_history: shape (num_points, T, E)
        epochs: list of epoch numbers (e.g. [0, 1, 2, ..., E_max])
    """
    _, num_tasks, num_experts = gate_history.shape
    ncols = max(num_tasks, 2)
    fig, axes = plt.subplots(2, ncols, figsize=(5.2 * ncols, 8.2), constrained_layout=True)

    # Top row: per-task softmax gate weight evolution over epochs
    for t in range(ncols):
        ax = axes[0, t]
        if t < num_tasks:
            for e in range(num_experts):
                ax.plot(epochs, gate_history[:, t, e], marker="o", markersize=3, label=f"E{e}")
            ax.set_title(f"Task {t}: Softmax Gate Weights")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Mean Gate Weight")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(True, alpha=0.3)
            ax.legend(ncol=2, fontsize=7, loc="upper right")
        else:
            ax.axis("off")

    # Bottom-left: final epoch Task x Expert heatmap
    ax_hm = axes[1, 0]
    final_w = gate_history[-1]  # (T, E)
    im = ax_hm.imshow(final_w, aspect="auto", vmin=0.0, vmax=max(0.5, float(final_w.max())), cmap="Blues")
    ax_hm.set_title(f"Final Gate Weights (Epoch {epochs[-1]})")
    ax_hm.set_xlabel("Expert Index")
    ax_hm.set_ylabel("Task Index")
    ax_hm.set_xticks(range(num_experts))
    ax_hm.set_xticklabels([f"E{e}" for e in range(num_experts)], fontsize=8)
    ax_hm.set_yticks(range(num_tasks))
    ax_hm.set_yticklabels([f"T{t}" for t in range(num_tasks)], fontsize=8)
    for t in range(num_tasks):
        for e in range(num_experts):
            val = final_w[t, e]
            color = "white" if val > 0.35 else "black"
            ax_hm.text(e, t, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)

    # Bottom-right: Differentiation (JSD), Entropy, and Val Mean AUC
    ax_curve = axes[1, 1]
    ax_curve.plot(epochs, jsds, marker="s", markersize=3, label="Task Gate JSD (diff)", color="tab:red")
    ax_curve.plot(
        epochs, entropies, marker="^", markersize=3, label="Mean Gate Entropy", color="tab:orange"
    )
    ax_curve.plot(epochs, val_aucs, marker="o", markersize=3, label="Val Mean AUC", color="tab:blue")
    ax_curve.set_title("Expert Differentiation & Val AUC")
    ax_curve.set_xlabel("Epoch")
    ax_curve.set_ylabel("Score")
    ax_curve.set_ylim(0.0, 1.05)
    ax_curve.grid(True, alpha=0.3)
    ax_curve.legend(fontsize=8)

    for col in range(2, ncols):
        axes[1, col].axis("off")

    fig.suptitle(f"{model_name} on {dataset_name}", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

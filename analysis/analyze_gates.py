from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from dataset_generation import load_dataset
from models import build_model

MOE_MODELS = [
    "mmoe",
    "snr",
    "youtube_mmoe",
    "ple",
    "dselect_k",
    "mvke",
    "adatt",
    "stem",
    "home",
]

STRUCTURED_MODELS = {"ple", "adatt", "stem", "home"}

DATASETS = [
    "corr_high",
    "corr_zero",
    "corr_neg",
    "imbalanced_pr",
    "hierarchical_4task",
    "stem_comparable",
]


@torch.no_grad()
def infer_test_gates(
    run_dir: Path,
    test_arrays: dict[str, np.ndarray],
    ds_cfg: dict[str, Any],
    device: torch.device,
    batch_size: int = 8192,
) -> np.ndarray:
    """Load checkpoint_best.pt and return per-sample test gate weights of shape (N, T, E)."""
    with (run_dir / "config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    model = build_model(
        cfg["model_name"],
        num_users=ds_cfg["num_users"],
        num_items=ds_cfg["num_items"],
        num_topics=ds_cfg["num_topics"],
        num_tasks=ds_cfg["num_tasks"],
        embed_dim=cfg["embed_dim"],
        tower_dim=cfg["tower_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_experts=cfg["num_experts"],
        num_spec_experts=cfg["num_spec_experts"],
        num_shared_experts=cfg["num_shared_experts"],
    ).to(device)

    ckpt = torch.load(run_dir / "checkpoint_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    u = torch.from_numpy(test_arrays["user_id"].astype(np.int64)).to(device)
    i = torch.from_numpy(test_arrays["item_id"].astype(np.int64)).to(device)
    t = torch.from_numpy(test_arrays["topic_id"].astype(np.int64)).to(device)

    gates_chunks = []
    n = u.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        out = model(u[start:end], i[start:end], t[start:end])
        gates_chunks.append(out.gate_weights["main"].cpu().numpy())
    return np.concatenate(gates_chunks, axis=0)  # (N, T, E)


def compute_detailed_gate_stats(
    gates: np.ndarray,
    topic_ids: np.ndarray,
    num_topics: int,
    model_name: str,
    num_spec: int = 2,
) -> dict[str, Any]:
    """Compute rich runtime gate usage statistics from (N, T, E) gate outputs."""
    _, num_tasks, num_experts = gates.shape
    eps = 1e-12

    mean_gate = gates.mean(axis=0)  # (T, E)
    # Effective number of experts per task: exp(H(mean_gate))
    p = np.clip(mean_gate, eps, 1.0)
    ent_mean = -np.sum(p * np.log(p), axis=-1)  # (T,)
    eff_experts_mean = np.exp(ent_mean)  # (T,)

    # Per-sample entropy vs batch-mean entropy (gap = Mutual Information I(X; Expert | Task))
    p_samp = np.clip(gates, eps, 1.0)
    ent_samp = -np.sum(p_samp * np.log(p_samp), axis=-1).mean(axis=0)  # (T,)
    mi_input_expert = np.maximum(ent_mean - ent_samp, 0.0)  # nats

    # Per-sample std across inputs (how much gate varies per sample)
    sample_std = float(gates.std(axis=0).mean())

    # Dead experts: max weight across all tasks < 0.01
    max_per_expert = mean_gate.max(axis=0)  # (E,)
    dead_expert_count = int((max_per_expert < 0.01).sum())
    dead_expert_ratio = float(dead_expert_count / num_experts)

    # Top-1 expert dominance per task (max weight in mean_gate)
    top1_mean_weight = float(mean_gate.max(axis=-1).mean())
    # Top-1 switching diversity: how many distinct experts ever win argmax per task
    top1_idx = np.argmax(gates, axis=-1)  # (N, T)
    active_top1_counts = [int(len(np.unique(top1_idx[:, t]))) for t in range(num_tasks)]

    # Topic-conditional variation
    topic_means = []
    for k in range(num_topics):
        mask = topic_ids == k
        if np.any(mask):
            topic_means.append(gates[mask].mean(axis=0))
    topic_std = float(np.std(np.stack(topic_means, axis=0), axis=0).mean()) if len(topic_means) > 1 else 0.0

    # Pairwise cosine similarity between task mean gate vectors
    norms = np.linalg.norm(mean_gate, axis=-1, keepdims=True) + eps
    normed = mean_gate / norms
    cos_mat = normed @ normed.T  # (T, T)
    off_diag = [cos_mat[a, b] for a in range(num_tasks) for b in range(a + 1, num_tasks)]
    mean_task_cos = float(np.mean(off_diag)) if off_diag else 1.0

    stats: dict[str, Any] = {
        "num_tasks": num_tasks,
        "num_experts": num_experts,
        "eff_experts_mean": round(float(eff_experts_mean.mean()), 3),
        "eff_experts_ratio": round(float(eff_experts_mean.mean() / num_experts), 4),
        "dead_expert_count": dead_expert_count,
        "dead_expert_ratio": round(dead_expert_ratio, 4),
        "top1_mean_weight": round(top1_mean_weight, 4),
        "active_top1_experts_mean": round(float(np.mean(active_top1_counts)), 2),
        "sample_gate_std": round(sample_std, 5),
        "input_expert_mi": round(float(mi_input_expert.mean()), 5),
        "topic_gate_std": round(topic_std, 5),
        "mean_task_cosine": round(mean_task_cos, 4),
        "own_spec_weight": np.nan,
        "other_spec_weight": np.nan,
        "shared_weight": np.nan,
    }

    # For models with explicit [spec_0 | ... | spec_{T-1} | shared] expert layout
    if model_name in STRUCTURED_MODELS and num_experts > num_tasks * num_spec:
        own_w, other_w, sh_w = [], [], []
        spec_total = num_tasks * num_spec
        for t in range(num_tasks):
            s0 = t * num_spec
            s1 = s0 + num_spec
            own = float(mean_gate[t, s0:s1].sum())
            shared = float(mean_gate[t, spec_total:].sum())
            other = float(mean_gate[t, :spec_total].sum() - own)
            own_w.append(own)
            other_w.append(other)
            sh_w.append(shared)
        stats["own_spec_weight"] = round(float(np.mean(own_w)), 4)
        stats["other_spec_weight"] = round(float(np.mean(other_w)), 4)
        stats["shared_weight"] = round(float(np.mean(sh_w)), 4)

    return stats


def _save_compact_png(fig: plt.Figure, out_path: Path, dpi: int = 105, colors: int = 128) -> None:
    """Save a crisp, GitHub-friendly compact indexed PNG."""
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    with Image.open(out_path) as img:
        quantized = img.convert("RGB").quantize(colors=colors, method=Image.Quantize.FASTOCTREE)
        quantized.save(out_path, format="PNG", optimize=True, compress_level=9)


def plot_task_expert_heatmaps(
    mean_gates_map: dict[tuple[str, str], np.ndarray],
    target_datasets: list[str],
    out_path: Path,
) -> None:
    """Grid of Task x Expert mean gate weight heatmaps: rows=datasets, cols=9 MoE models."""
    nrows = len(target_datasets)
    ncols = len(MOE_MODELS)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 2.5 * nrows), constrained_layout=True)

    for r, ds in enumerate(target_datasets):
        for c, m in enumerate(MOE_MODELS):
            ax = axes[r, c]
            g = mean_gates_map.get((ds, m))
            if g is None:
                ax.axis("off")
                continue
            im = ax.imshow(g, aspect="auto", cmap="Blues", vmin=0.0, vmax=max(0.45, float(g.max())))
            if r == 0:
                ax.set_title(m, fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(ds, fontsize=9, fontweight="bold")
            ax.set_xticks(range(g.shape[1]))
            ax.set_xticklabels([f"{e}" for e in range(g.shape[1])], fontsize=6.5)
            ax.set_yticks(range(g.shape[0]))
            ax.set_yticklabels([f"T{t}" for t in range(g.shape[0])], fontsize=7.5)
            for t in range(g.shape[0]):
                for e in range(g.shape[1]):
                    val = g[t, e]
                    if val >= 0.05:
                        txt_c = "white" if val > 0.35 else "black"
                        ax.text(e, t, f"{val:.2f}", ha="center", va="center", fontsize=6, color=txt_c)

    fig.suptitle(
        "Runtime Mean Gate Weights (Task x Expert) across 9 MoE Generations (400k Test Set)",
        fontsize=13,
        fontweight="bold",
    )
    _save_compact_png(fig, out_path)


def plot_input_dependence_and_collapse(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Compare effective expert usage, dead expert ratio, and input-dependent routing per model."""
    agg = (
        metrics_df.groupby("model")
        .agg(
            eff_ratio=("eff_experts_ratio", "mean"),
            dead_ratio=("dead_expert_ratio", "mean"),
            sample_std=("sample_gate_std", "mean"),
            topic_std=("topic_gate_std", "mean"),
            mi=("input_expert_mi", "mean"),
        )
        .reindex(MOE_MODELS)
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    x = np.arange(len(MOE_MODELS))

    # Panel 1: Effective Experts Ratio & Dead Expert Ratio
    w = 0.38
    axes[0].bar(x - w / 2, agg["eff_ratio"], width=w, label="Effective Experts / Total", color="tab:blue")
    axes[0].bar(x + w / 2, agg["dead_ratio"], width=w, label="Dead Experts (<1% weight)", color="tab:red", alpha=0.85)
    axes[0].set_title("Expert Utilization vs. Collapse (Avg across 6 Datasets)", fontsize=10.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(MOE_MODELS, rotation=30, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 1.1)
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    # Panel 2: Sample-level Gate Std (Input Dependence)
    axes[1].bar(x, agg["sample_std"], color="tab:green", alpha=0.85)
    axes[1].set_title("Input-Dependent Routing: Per-Sample Gate Std", fontsize=10.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(MOE_MODELS, rotation=30, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Mean Std across Test Samples")
    axes[1].grid(True, axis="y", alpha=0.3)

    # Panel 3: Topic-conditional Gate Std
    axes[2].bar(x, agg["topic_std"], color="tab:purple", alpha=0.85)
    axes[2].set_title("Topic-Conditional Routing: Std across Topics", fontsize=10.5, fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(MOE_MODELS, rotation=30, ha="right", fontsize=8.5)
    axes[2].set_ylabel("Mean Std across topic_id")
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Runtime Gate Health: Utilization, Collapse, and Input/Topic Sensitivity", fontsize=13, fontweight="bold")
    _save_compact_png(fig, out_path)


def plot_4task_similarity_blocks(
    mean_gates_map: dict[tuple[str, str], np.ndarray],
    out_path: Path,
) -> None:
    """4x4 Task-to-Task Gate Cosine Similarity on hierarchical_4task (Ground Truth: [T0,T1] vs [T2,T3])."""
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.2), constrained_layout=True)

    # Panel 0: Ground-truth latent correlation matrix
    gt = np.array(
        [
            [1.0, 0.8, -0.2, -0.2],
            [0.8, 1.0, -0.2, -0.2],
            [-0.2, -0.2, 1.0, 0.8],
            [-0.2, -0.2, 0.8, 1.0],
        ]
    )
    ax0 = axes[0, 0]
    ax0.imshow(gt, cmap="RdBu_r", vmin=-0.5, vmax=1.0)
    ax0.set_title("Ground Truth\n(Task Corr Matrix)", fontsize=9.5, fontweight="bold")
    ax0.set_xticks(range(4))
    ax0.set_xticklabels(["T0", "T1", "T2", "T3"], fontsize=8)
    ax0.set_yticks(range(4))
    ax0.set_yticklabels(["T0", "T1", "T2", "T3"], fontsize=8)
    for r in range(4):
        for c in range(4):
            ax0.text(c, r, f"{gt[r,c]:.1f}", ha="center", va="center", fontsize=8, color="black")

    for idx, m in enumerate(MOE_MODELS):
        ax = axes[(idx + 1) // 5, (idx + 1) % 5]
        g = mean_gates_map.get(("hierarchical_4task", m))
        if g is None:
            ax.axis("off")
            continue
        norms = np.linalg.norm(g, axis=-1, keepdims=True) + 1e-12
        cos_mat = (g / norms) @ (g / norms).T
        ax.imshow(cos_mat, cmap="YlOrRd", vmin=0.0, vmax=1.0)
        ax.set_title(f"{m}\n(Gate Cosine Sim)", fontsize=9.5, fontweight="bold")
        ax.set_xticks(range(4))
        ax.set_xticklabels(["T0", "T1", "T2", "T3"], fontsize=8)
        ax.set_yticks(range(4))
        ax.set_yticklabels(["T0", "T1", "T2", "T3"], fontsize=8)
        for r in range(4):
            for c in range(4):
                v = cos_mat[r, c]
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.65 else "black")

    fig.suptitle(
        "hierarchical_4task: Does Gate Similarity Recover the 2x2 Task Block Structure?",
        fontsize=13,
        fontweight="bold",
    )
    _save_compact_png(fig, out_path)


def plot_expert_role_breakdown(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Stacked bars of Own-Specific vs Other-Specific vs Shared weight for PLE, AdaTT, STEM, HoME."""
    struct_models = ["ple", "adatt", "stem", "home"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), sharey=True, constrained_layout=True)

    for ax, m in zip(axes, struct_models):
        sub = metrics_df[metrics_df["model"] == m].set_index("dataset").reindex(DATASETS)
        x = np.arange(len(DATASETS))
        own = sub["own_spec_weight"].fillna(0).values
        other = sub["other_spec_weight"].fillna(0).values
        shared = sub["shared_weight"].fillna(0).values

        ax.bar(x, own, label="Own Task-Specific", color="tab:blue")
        ax.bar(x, shared, bottom=own, label="Shared Experts", color="tab:green")
        ax.bar(x, other, bottom=own + shared, label="Other Tasks' Specific", color="tab:orange")
        ax.set_title(m, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(DATASETS, rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].set_ylabel("Fraction of Total Gate Weight")
    axes[-1].legend(loc="upper right", fontsize=8)
    fig.suptitle(
        "Structured MoE Models: Weight Allocation (Own Specific vs. Shared vs. Other Specific)",
        fontsize=13,
        fontweight="bold",
    )
    _save_compact_png(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze runtime gate usage across trained 400k models.")
    parser.add_argument("--runs-root", type=str, default="experiments/runs_400k")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="analysis/outputs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_hp_df = pd.read_csv(runs_root / "summary_best_hp.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows: list[dict[str, Any]] = []
    mean_gates_map: dict[tuple[str, str], np.ndarray] = {}
    sample_examples: dict[str, dict[str, Any]] = {}

    for ds in DATASETS:
        splits, meta = load_dataset(data_root / ds)
        test_arr = splits["test"]
        ds_cfg = meta["config"]

        for m in MOE_MODELS:
            match = best_hp_df[(best_hp_df["dataset"] == ds) & (best_hp_df["model"] == m)]
            if match.empty:
                continue
            lr = float(match["lr"].iloc[0])
            wd = float(match["weight_decay"].iloc[0])
            run_dir = runs_root / ds / f"{m}_lr{lr:g}_wd{wd:g}_seed{args.seed}"
            if not (run_dir / "checkpoint_best.pt").exists():
                continue

            gates = infer_test_gates(run_dir, test_arr, ds_cfg, device)
            mean_gates_map[(ds, m)] = gates.mean(axis=0)

            stats = compute_detailed_gate_stats(
                gates=gates,
                topic_ids=test_arr["topic_id"],
                num_topics=ds_cfg["num_topics"],
                model_name=m,
            )
            stats["dataset"] = ds
            stats["model"] = m
            stats["lr"] = lr
            stats["weight_decay"] = wd
            stats["test_auc_mean"] = float(match["test_auc_mean"].iloc[0])
            stats["gate_jsd_mean"] = float(match["gate_jsd_mean"].iloc[0])
            rows.append(stats)

            # Save 3 concrete sample gate vectors on corr_neg and hierarchical_4task
            if ds in ("corr_neg", "hierarchical_4task") and m in ("mmoe", "youtube_mmoe", "dselect_k", "ple", "mvke", "home"):
                key = f"{ds}__{m}"
                sample_examples[key] = {
                    "samples": [
                        {
                            "user_id": int(test_arr["user_id"][idx]),
                            "item_id": int(test_arr["item_id"][idx]),
                            "topic_id": int(test_arr["topic_id"][idx]),
                            "gate_weights": np.round(gates[idx], 3).tolist(),
                        }
                        for idx in (0, 1, 2)
                    ]
                }

    metrics_df = pd.DataFrame(rows)
    col_order = [
        "dataset", "model", "test_auc_mean", "gate_jsd_mean", "mean_task_cosine",
        "eff_experts_mean", "eff_experts_ratio", "dead_expert_count", "dead_expert_ratio",
        "top1_mean_weight", "active_top1_experts_mean", "sample_gate_std",
        "input_expert_mi", "topic_gate_std", "own_spec_weight", "shared_weight", "other_spec_weight",
        "lr", "weight_decay", "num_tasks", "num_experts",
    ]
    metrics_df = metrics_df[col_order]
    metrics_df.to_csv(out_dir / "gate_usage_metrics.csv", index=False)

    with (out_dir / "sample_gate_examples.json").open("w", encoding="utf-8") as f:
        json.dump(sample_examples, f, indent=2)

    # Generate 4 analysis figures
    plot_task_expert_heatmaps(
        mean_gates_map,
        target_datasets=["corr_high", "corr_neg", "imbalanced_pr", "hierarchical_4task"],
        out_path=out_dir / "fig1_task_expert_heatmaps.png",
    )
    plot_input_dependence_and_collapse(
        metrics_df, out_path=out_dir / "fig2_input_dependence_and_collapse.png"
    )
    plot_4task_similarity_blocks(
        mean_gates_map, out_path=out_dir / "fig3_4task_similarity_blocks.png"
    )
    plot_expert_role_breakdown(
        metrics_df, out_path=out_dir / "fig4_expert_role_breakdown.png"
    )

    print("=== Runtime Gate Usage Summary (Avg across 6 Datasets) ===")
    summary_by_model = (
        metrics_df.groupby("model")[
            [
                "eff_experts_ratio",
                "dead_expert_ratio",
                "top1_mean_weight",
                "sample_gate_std",
                "topic_gate_std",
                "gate_jsd_mean",
                "own_spec_weight",
                "shared_weight",
                "other_spec_weight",
            ]
        ]
        .mean()
        .reindex(MOE_MODELS)
        .round(4)
    )
    print(summary_by_model.to_string())
    print(f"\nSaved metrics and 4 figures -> {out_dir}")


if __name__ == "__main__":
    main()

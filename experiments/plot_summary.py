from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_ORDER = [
    "shared_bottom",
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

DATASET_ORDER = [
    "corr_high",
    "corr_zero",
    "corr_neg",
    "imbalanced_pr",
    "hierarchical_4task",
    "stem_comparable",
]

DATASET_TITLES = {
    "corr_high": "corr_high (rho=+0.8)",
    "corr_zero": "corr_zero (rho=0.0)",
    "corr_neg": "corr_neg (rho=-0.5)",
    "imbalanced_pr": "imbalanced_pr (0.20 vs 0.005)",
    "hierarchical_4task": "hierarchical_4task (4 tasks)",
    "stem_comparable": "stem_comparable (rho=-0.3 + bias)",
}

MODEL_COLORS = {
    "shared_bottom": "#444444",
    "mmoe": "#1f77b4",
    "snr": "#8c564b",
    "youtube_mmoe": "#ff7f0e",
    "ple": "#2ca02c",
    "dselect_k": "#d62728",
    "mvke": "#9467bd",
    "adatt": "#17becf",
    "stem": "#e377c2",
    "home": "#7f7f7f",
}

MODEL_MARKERS = {
    "shared_bottom": "x",
    "mmoe": "o",
    "snr": "v",
    "youtube_mmoe": "s",
    "ple": "D",
    "dselect_k": "^",
    "mvke": "P",
    "adatt": "*",
    "stem": "h",
    "home": "p",
}


def load_best_hp_3seed(grouped_csv: Path, min_seeds: int = 3) -> pd.DataFrame:
    """Select best HP per (dataset, model) restricted to runs with at least min_seeds."""
    df = pd.read_csv(grouped_csv)
    df = df[df["n_seeds"] >= min_seeds].copy()
    best = (
        df.sort_values(
            ["dataset", "model", "val_auc_mean", "test_auc_mean"],
            ascending=[True, True, False, False],
        )
        .groupby(["dataset", "model"], as_index=False)
        .first()
    )
    return best


def plot_auc_vs_jsd_scatter(best_df: pd.DataFrame, out_path: Path) -> None:
    """2x3 scatter grid: Gate JSD (x) vs Test Mean AUC (y) per dataset."""
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=True)

    for idx, ds in enumerate(DATASET_ORDER):
        ax = axes[idx // 3, idx % 3]
        sub = best_df[best_df["dataset"] == ds]
        if sub.empty:
            ax.axis("off")
            continue

        # Reference horizontal line for Shared-Bottom (no gate)
        sb = sub[sub["model"] == "shared_bottom"]
        if not sb.empty:
            sb_auc = float(sb["test_auc_mean"].iloc[0])
            ax.axhline(
                sb_auc,
                color="#444444",
                linestyle="--",
                linewidth=1.3,
                alpha=0.8,
                label=f"shared_bottom ({sb_auc:.4f})",
            )

        moe_sub = sub[sub["model"] != "shared_bottom"]
        for _, row in moe_sub.iterrows():
            m = row["model"]
            x = float(row["gate_jsd_mean"])
            y = float(row["test_auc_mean"])
            xerr = float(row["gate_jsd_std"]) if not np.isnan(row["gate_jsd_std"]) else 0.0
            yerr = float(row["test_auc_std"]) if not np.isnan(row["test_auc_std"]) else 0.0

            ax.errorbar(
                x,
                y,
                xerr=xerr,
                yerr=yerr,
                fmt=MODEL_MARKERS.get(m, "o"),
                color=MODEL_COLORS.get(m, "tab:blue"),
                markersize=8,
                elinewidth=1.1,
                capsize=2.5,
                alpha=0.92,
                zorder=4,
            )
            ax.annotate(
                m,
                (x, y),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color=MODEL_COLORS.get(m, "black"),
                zorder=5,
            )

        ax.set_title(DATASET_TITLES.get(ds, ds), fontsize=11, fontweight="bold")
        ax.set_xlabel("Gate Weight Differentiation (Task Gate JSD)", fontsize=9.5)
        ax.set_ylabel("Test Mean AUC (3-seed mean +/- std)", fontsize=9.5)
        ax.set_xlim(-0.05, 1.0)
        ax.grid(True, alpha=0.3)
        if not sb.empty:
            ax.legend(loc="lower left", fontsize=8)

    fig.suptitle(
        "Test Mean AUC vs. Expert Gate Weight Differentiation (Best HP, 3-Seed Mean)",
        fontsize=14,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_corr_sweep(best_df: pd.DataFrame, out_path: Path) -> None:
    """Line plots across corr_high (+0.8) -> corr_zero (0.0) -> corr_neg (-0.5)."""
    corr_ds = ["corr_high", "corr_zero", "corr_neg"]
    x_labels = ["+0.8\n(corr_high)", "0.0\n(corr_zero)", "-0.5\n(corr_neg)"]
    x_pos = np.arange(len(corr_ds))

    fig, (ax_jsd, ax_auc) = plt.subplots(1, 2, figsize=(14, 5.6), constrained_layout=True)

    for m in MODEL_ORDER:
        sub = best_df[(best_df["model"] == m) & (best_df["dataset"].isin(corr_ds))]
        if sub.empty:
            continue
        sub = sub.set_index("dataset").reindex(corr_ds)
        color = MODEL_COLORS[m]
        marker = MODEL_MARKERS[m]

        # Right panel: AUC
        ax_auc.errorbar(
            x_pos,
            sub["test_auc_mean"].values,
            yerr=sub["test_auc_std"].fillna(0.0).values,
            marker=marker,
            color=color,
            linewidth=1.8 if m != "shared_bottom" else 1.4,
            linestyle="--" if m == "shared_bottom" else "-",
            capsize=3,
            label=m,
        )

        # Left panel: Gate JSD (skip shared_bottom)
        if m != "shared_bottom":
            ax_jsd.errorbar(
                x_pos,
                sub["gate_jsd_mean"].values,
                yerr=sub["gate_jsd_std"].fillna(0.0).values,
                marker=marker,
                color=color,
                linewidth=1.8,
                capsize=3,
                label=m,
            )

    ax_jsd.set_title("Expert Differentiation (Gate JSD) vs. Task Correlation", fontsize=11, fontweight="bold")
    ax_jsd.set_xticks(x_pos)
    ax_jsd.set_xticklabels(x_labels)
    ax_jsd.set_xlabel("Latent Task Correlation (rho)")
    ax_jsd.set_ylabel("Task Gate JSD (0=Shared, 1=Disjoint)")
    ax_jsd.set_ylim(-0.03, 0.95)
    ax_jsd.grid(True, alpha=0.3)
    ax_jsd.legend(ncol=2, fontsize=8, loc="upper left")

    ax_auc.set_title("Test Mean AUC vs. Task Correlation", fontsize=11, fontweight="bold")
    ax_auc.set_xticks(x_pos)
    ax_auc.set_xticklabels(x_labels)
    ax_auc.set_xlabel("Latent Task Correlation (rho)")
    ax_auc.set_ylabel("Test Mean AUC")
    ax_auc.grid(True, alpha=0.3)
    ax_auc.legend(ncol=2, fontsize=8, loc="lower left")

    fig.suptitle(
        "Effect of Task Correlation on Expert Differentiation and Accuracy (3-Seed Mean)",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_heatmaps(best_df: pd.DataFrame, out_path: Path) -> None:
    """Side-by-side heatmaps: Test Mean AUC (left) and Gate JSD (right)."""
    auc_piv = best_df.pivot(index="model", columns="dataset", values="test_auc_mean").reindex(
        index=MODEL_ORDER, columns=DATASET_ORDER
    )
    jsd_piv = best_df.pivot(index="model", columns="dataset", values="gate_jsd_mean").reindex(
        index=MODEL_ORDER, columns=DATASET_ORDER
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), constrained_layout=True)

    # Column-wise normalized colors for AUC so relative ranking per dataset is clear
    auc_vals = auc_piv.values.astype(float)
    col_min = np.nanmin(auc_vals, axis=0, keepdims=True)
    col_max = np.nanmax(auc_vals, axis=0, keepdims=True)
    auc_norm = (auc_vals - col_min) / np.maximum(col_max - col_min, 1e-6)

    im1 = ax1.imshow(auc_norm, aspect="auto", cmap="YlGn", vmin=0.0, vmax=1.0)
    ax1.set_title("Test Mean AUC (color scaled per dataset)", fontsize=11, fontweight="bold")
    ax1.set_xticks(range(len(DATASET_ORDER)))
    ax1.set_xticklabels(DATASET_ORDER, rotation=25, ha="right", fontsize=9)
    ax1.set_yticks(range(len(MODEL_ORDER)))
    ax1.set_yticklabels(MODEL_ORDER, fontsize=9.5)
    for r in range(len(MODEL_ORDER)):
        for c in range(len(DATASET_ORDER)):
            v = auc_vals[r, c]
            if not np.isnan(v):
                is_best = np.isclose(v, col_max[0, c], atol=1e-5)
                txt_color = "white" if auc_norm[r, c] > 0.65 else "black"
                ax1.text(
                    c,
                    r,
                    f"{v:.4f}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold" if is_best else "normal",
                    color=txt_color,
                )
    fig.colorbar(im1, ax=ax1, fraction=0.035, pad=0.03, label="Relative rank within dataset")

    jsd_vals = jsd_piv.values.astype(float)
    im2 = ax2.imshow(jsd_vals, aspect="auto", cmap="OrRd", vmin=0.0, vmax=0.9)
    ax2.set_title("Expert Gate Differentiation (Task Gate JSD)", fontsize=11, fontweight="bold")
    ax2.set_xticks(range(len(DATASET_ORDER)))
    ax2.set_xticklabels(DATASET_ORDER, rotation=25, ha="right", fontsize=9)
    ax2.set_yticks(range(len(MODEL_ORDER)))
    ax2.set_yticklabels(MODEL_ORDER, fontsize=9.5)
    for r in range(len(MODEL_ORDER)):
        for c in range(len(DATASET_ORDER)):
            v = jsd_vals[r, c]
            if np.isnan(v):
                ax2.text(c, r, "-", ha="center", va="center", fontsize=8.5, color="#666666")
            else:
                txt_color = "white" if v > 0.5 else "black"
                ax2.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=8.5, color=txt_color)
    fig.colorbar(im2, ax=ax2, fraction=0.035, pad=0.03, label="Task Gate JSD")

    fig.suptitle(
        "All Models x All Datasets: Accuracy vs. Expert Gate Differentiation",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot AUC vs Gate Differentiation summary charts.")
    parser.add_argument("--grouped-csv", type=str, default="experiments/runs/summary_grouped.csv")
    parser.add_argument("--out-dir", type=str, default="experiments/runs/plots")
    parser.add_argument("--min-seeds", type=int, default=3)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_df = load_best_hp_3seed(Path(args.grouped_csv), min_seeds=args.min_seeds)

    p1 = out_dir / "auc_vs_gate_jsd_scatter.png"
    p2 = out_dir / "corr_sweep_auc_and_jsd.png"
    p3 = out_dir / "dataset_model_heatmaps.png"

    plot_auc_vs_jsd_scatter(best_df, p1)
    plot_corr_sweep(best_df, p2)
    plot_heatmaps(best_df, p3)
    print(f"Generated plots:\n  - {p1}\n  - {p2}\n  - {p3}")


if __name__ == "__main__":
    main()

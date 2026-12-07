from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def collect_runs(runs_root: str | Path) -> pd.DataFrame:
    """Scan experiments/runs for completed runs and return a summary DataFrame."""
    root = Path(runs_root)
    rows = []
    for metrics_path in sorted(root.rglob("test_metrics.json")):
        run_dir = metrics_path.parent
        cfg_path = run_dir / "config.json"
        if not cfg_path.exists():
            continue
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
        with metrics_path.open("r", encoding="utf-8") as f:
            res = json.load(f)

        gate = res.get("gate", {})
        comp = res.get("comparable_subset", {})
        row = {
            "dataset": cfg["dataset_name"],
            "model": cfg["model_name"],
            "lr": cfg.get("lr", np.nan),
            "weight_decay": cfg.get("weight_decay", np.nan),
            "seed": cfg["seed"],
            "params": cfg.get("num_parameters"),
            "best_epoch": res["best_epoch"],
            "best_val_auc": round(res.get("best_val_mean_auc", np.nan), 4),
            "test_mean_auc": round(res["test"]["mean_auc"], 4),
            "task_aucs": [round(a, 4) for a in res["test"]["task_auc"]],
            "gate_jsd": gate.get("task_gate_jsd", np.nan),
            "gate_l1": gate.get("task_gate_l1", np.nan),
            "gate_mean_entropy": (
                round(float(np.mean(gate["mean_gate_entropy"])), 4)
                if "mean_gate_entropy" in gate
                else np.nan
            ),
            "topic_gate_std": gate.get("topic_gate_std", np.nan),
            "comparable_auc": (
                round(comp["comparable"]["mean_auc"], 4)
                if "comparable" in comp and not np.isnan(comp["comparable"]["mean_auc"])
                else np.nan
            ),
            "run_dir": str(run_dir),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            ["dataset", "test_mean_auc"], ascending=[True, False]
        ).reset_index(drop=True)
    return df


def aggregate_runs(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute multi-seed mean/std per (dataset, model, lr, weight_decay) and best-HP table."""
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    group_cols = ["dataset", "model", "lr", "weight_decay"]
    grouped = (
        df.groupby(group_cols, dropna=False)
        .agg(
            n_seeds=("seed", "count"),
            val_auc_mean=("best_val_auc", "mean"),
            val_auc_std=("best_val_auc", "std"),
            test_auc_mean=("test_mean_auc", "mean"),
            test_auc_std=("test_mean_auc", "std"),
            gate_jsd_mean=("gate_jsd", "mean"),
            gate_jsd_std=("gate_jsd", "std"),
            gate_l1_mean=("gate_l1", "mean"),
            gate_ent_mean=("gate_mean_entropy", "mean"),
            topic_gate_std_mean=("topic_gate_std", "mean"),
            comparable_auc_mean=("comparable_auc", "mean"),
        )
        .reset_index()
    )
    for col in grouped.columns:
        if col not in group_cols + ["n_seeds"]:
            grouped[col] = grouped[col].round(4)

    grouped = grouped.sort_values(
        ["dataset", "test_auc_mean"], ascending=[True, False]
    ).reset_index(drop=True)

    # Select best HP per (dataset, model) by validation AUC mean (tie-break by test AUC mean)
    best_hp = (
        grouped.sort_values(
            ["dataset", "model", "val_auc_mean", "test_auc_mean"],
            ascending=[True, True, False, False],
        )
        .groupby(["dataset", "model"], as_index=False)
        .first()
        .sort_values(["dataset", "test_auc_mean"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return grouped, best_hp


def summarize_runs(
    runs_root: str | Path = "experiments/runs",
    out_csv: str | Path = "experiments/runs/summary.csv",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = collect_runs(runs_root)
    if df.empty:
        return df, pd.DataFrame(), pd.DataFrame()

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    grouped, best_hp = aggregate_runs(df)
    grouped.to_csv(out_path.with_name("summary_grouped.csv"), index=False)
    best_hp.to_csv(out_path.with_name("summary_best_hp.csv"), index=False)
    return df, grouped, best_hp


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Aggregate and compare experiment runs.")
    parser.add_argument("--runs-root", type=str, default="experiments/runs")
    parser.add_argument("--out-csv", type=str, default="experiments/runs/summary.csv")
    args = parser.parse_args(argv)

    df, grouped, best_hp = summarize_runs(args.runs_root, args.out_csv)
    if df.empty:
        print(f"No completed runs found under {args.runs_root}")
        return

    print("=== Best HP per (Dataset, Model) [averaged across seeds] ===")
    print(best_hp.to_string(index=False))
    out_dir = Path(args.out_csv).parent
    print(
        f"\nSaved: {out_dir / 'summary.csv'}, "
        f"{out_dir / 'summary_grouped.csv'}, "
        f"{out_dir / 'summary_best_hp.csv'}"
    )


if __name__ == "__main__":
    main()

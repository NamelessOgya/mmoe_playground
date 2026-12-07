from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset_generation import load_dataset
from models import build_model

DEFAULT_MODELS = [
    "mmoe",
    "youtube_mmoe",
    "ple",
    "dselect_k",
    "mvke",
    "adatt",
    "stem",
    "home",
]


@torch.no_grad()
def inspect_dataset_samples(
    dataset_name: str,
    sample_indices: list[int],
    models: list[str],
    runs_root: Path,
    data_root: Path,
    seed: int = 42,
) -> None:
    splits, meta = load_dataset(data_root / dataset_name)
    test_arr = splits["test"]
    ds_cfg = meta["config"]
    best_hp = pd.read_csv(runs_root / "summary_best_hp.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    idx_arr = np.asarray(sample_indices, dtype=np.int64)
    u = torch.from_numpy(test_arr["user_id"][idx_arr].astype(np.int64)).to(device)
    i = torch.from_numpy(test_arr["item_id"][idx_arr].astype(np.int64)).to(device)
    t = torch.from_numpy(test_arr["topic_id"][idx_arr].astype(np.int64)).to(device)
    y_true = test_arr["labels"][idx_arr]

    print(f"\n================ Dataset: {dataset_name} ================")
    for pos, sidx in enumerate(sample_indices):
        print(
            f"  Sample #{pos} (test_idx={sidx}): "
            f"user_id={int(u[pos])}, item_id={int(i[pos])}, topic_id={int(t[pos])}, "
            f"true_y={y_true[pos].tolist()}"
        )

    for m in models:
        match = best_hp[(best_hp["dataset"] == dataset_name) & (best_hp["model"] == m)]
        if match.empty:
            continue
        lr = float(match["lr"].iloc[0])
        wd = float(match["weight_decay"].iloc[0])
        run_dir = runs_root / dataset_name / f"{m}_lr{lr:g}_wd{wd:g}_seed{seed}"
        if not (run_dir / "checkpoint_best.pt").exists():
            continue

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

        out = model(u, i, t)
        probs = torch.sigmoid(out.logits).cpu().numpy()
        gates = out.gate_weights["main"].cpu().numpy()  # (S, T, E)
        num_tasks, num_experts = gates.shape[1], gates.shape[2]

        header = " ".join([f"  E{e}  " for e in range(num_experts)])
        print(f"\n--- Model: {m} (lr={lr:g}, wd={wd:g}, E={num_experts}) ---")
        print(f"{'Sample':<9} {'Task':<5} {'Pred':>6} | {header}")
        for pos in range(len(sample_indices)):
            for task_idx in range(num_tasks):
                w_str = " ".join([f"{gates[pos, task_idx, e]:6.3f}" for e in range(num_experts)])
                print(f"#{pos:<8} T{task_idx:<4} {probs[pos, task_idx]:6.3f} | {w_str}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Print concrete per-sample gate weights.")
    parser.add_argument("--datasets", nargs="+", default=["corr_neg", "hierarchical_4task"])
    parser.add_argument("--indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--runs-root", type=str, default="experiments/runs_400k")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for ds in args.datasets:
        inspect_dataset_samples(
            dataset_name=ds,
            sample_indices=args.indices,
            models=args.models,
            runs_root=Path(args.runs_root),
            data_root=Path(args.data_root),
            seed=args.seed,
        )


if __name__ == "__main__":
    main()

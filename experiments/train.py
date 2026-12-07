from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from models import MODEL_REGISTRY, build_model

from .data_utils import create_dataloaders
from .metrics import (
    compute_comparable_subset_auc,
    compute_gate_metrics,
    compute_task_metrics,
)
from .plotting import plot_gate_evolution


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_tensors(
    model: nn.Module,
    user_id_all: torch.Tensor,
    item_id_all: torch.Tensor,
    topic_id_all: torch.Tensor,
    labels_all: torch.Tensor,
    batch_size: int,
    num_topics: int,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray | None, np.ndarray, np.ndarray]:
    """Fast GPU-resident evaluation collecting task predictions + per-sample gate weights."""
    model.eval()
    n = user_id_all.shape[0]
    all_probs = []
    all_gates: list[np.ndarray] = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        out = model(
            user_id_all[start:end],
            item_id_all[start:end],
            topic_id_all[start:end],
        )
        all_probs.append(torch.sigmoid(out.logits).cpu().numpy())
        if "main" in out.gate_weights:
            all_gates.append(out.gate_weights["main"].cpu().numpy())

    labels_np = labels_all.cpu().numpy()
    probs_np = np.concatenate(all_probs, axis=0)
    topics_np = topic_id_all.cpu().numpy()

    task_metrics = compute_task_metrics(labels_np, probs_np)
    gate_metrics: dict[str, Any] = {}
    topic_gate: np.ndarray | None = None
    if all_gates:
        gates_np = np.concatenate(all_gates, axis=0)
        gate_metrics, topic_gate = compute_gate_metrics(
            gates_np, topic_ids=topics_np, num_topics=num_topics
        )

    return task_metrics, gate_metrics, topic_gate, labels_np, probs_np


def _split_to_device_tensors(
    split_arrays: dict[str, np.ndarray], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.from_numpy(split_arrays["user_id"].astype(np.int64)).to(device),
        torch.from_numpy(split_arrays["item_id"].astype(np.int64)).to(device),
        torch.from_numpy(split_arrays["topic_id"].astype(np.int64)).to(device),
        torch.from_numpy(split_arrays["labels"].astype(np.float32)).to(device),
    )


def train_one_run(
    model_name: str,
    dataset_dir: str | Path,
    output_root: str | Path = "experiments/runs",
    run_name: str | None = None,
    epochs: int = 30,
    batch_size: int = 2048,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    patience: int = 5,
    min_delta: float = 1e-4,
    scheduler: str = "plateau",
    lr_factor: float = 0.5,
    lr_patience: int = 2,
    embed_dim: int = 32,
    tower_dim: int = 32,
    hidden_dim: int = 64,
    num_experts: int = 8,
    num_spec_experts: int = 2,
    num_shared_experts: int = 2,
    seed: int = 42,
    device_str: str = "auto",
    save_plot: bool = True,
    skip_existing: bool = False,
    preloaded_data: tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]] | None = None,
) -> Path:
    """Train a single model on a dataset and log gate-weight evolution + checkpoints."""
    set_seed(seed)
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    if preloaded_data is not None:
        splits, metadata = preloaded_data
    else:
        _, splits, metadata = create_dataloaders(
            dataset_dir=dataset_dir, batch_size=batch_size, seed=seed
        )
    ds_cfg = metadata["config"]
    dataset_name = ds_cfg["name"]

    run_dir_name = run_name or f"{model_name}_lr{lr:g}_wd{weight_decay:g}_seed{seed}"
    run_dir = Path(output_root) / dataset_name / run_dir_name
    if skip_existing and (run_dir / "test_metrics.json").exists():
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    train_u, train_i, train_t, train_y = _split_to_device_tensors(splits["train"], device)
    val_u, val_i, val_t, val_y = _split_to_device_tensors(splits["val"], device)
    test_u, test_i, test_t, test_y = _split_to_device_tensors(splits["test"], device)

    model = build_model(
        model_name,
        num_users=ds_cfg["num_users"],
        num_items=ds_cfg["num_items"],
        num_topics=ds_cfg["num_topics"],
        num_tasks=ds_cfg["num_tasks"],
        embed_dim=embed_dim,
        tower_dim=tower_dim,
        hidden_dim=hidden_dim,
        num_experts=num_experts,
        num_spec_experts=num_spec_experts,
        num_shared_experts=num_shared_experts,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    lr_sched: torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None
    if scheduler == "plateau":
        lr_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=lr_factor,
            patience=lr_patience,
            threshold=min_delta,
            min_lr=1e-5,
        )
    elif scheduler == "cosine":
        lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1), eta_min=1e-5
        )
    elif scheduler == "none":
        lr_sched = None
    else:
        raise ValueError(f"Unknown scheduler '{scheduler}'. Expected 'plateau', 'cosine', or 'none'.")

    run_config = {
        "model_name": model_name,
        "dataset_dir": str(dataset_dir),
        "dataset_name": dataset_name,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "patience": patience,
        "min_delta": min_delta,
        "scheduler": scheduler,
        "lr_factor": lr_factor,
        "lr_patience": lr_patience,
        "embed_dim": embed_dim,
        "tower_dim": tower_dim,
        "hidden_dim": hidden_dim,
        "num_experts": num_experts,
        "num_spec_experts": num_spec_experts,
        "num_shared_experts": num_shared_experts,
        "seed": seed,
        "device": str(device),
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
    }
    with (run_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)

    history: list[dict[str, Any]] = []
    gate_history_list: list[np.ndarray] = []

    # Epoch 0: record initial (untrained) gate weights and validation metrics
    eval_bsz = max(batch_size * 4, 4096)
    val_m0, gate_m0, _, _, _ = evaluate_tensors(
        model, val_u, val_i, val_t, val_y, eval_bsz, ds_cfg["num_topics"]
    )
    history.append(
        {
            "epoch": 0,
            "lr": lr,
            "train_loss": None,
            "val": val_m0,
            "gate": gate_m0,
        }
    )
    if "mean_gate_weights" in gate_m0:
        gate_history_list.append(np.asarray(gate_m0["mean_gate_weights"], dtype=np.float32))

    best_val_auc = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    early_stopped = False
    stopped_epoch = epochs
    ckpt_path = run_dir / "checkpoint_best.pt"
    n_train = train_u.shape[0]
    perm_gen = torch.Generator(device=device)
    perm_gen.manual_seed(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        num_batches = 0
        perm = torch.randperm(n_train, generator=perm_gen, device=device)

        for start in range(0, n_train, batch_size):
            end = start + batch_size
            if end > n_train and n_train >= batch_size:
                # Drop last tiny batch to keep BatchNorm1d (HoME) stable
                break
            idx = perm[start:end]
            optimizer.zero_grad(set_to_none=True)
            out = model(train_u[idx], train_i[idx], train_t[idx])
            loss = criterion(out.logits, train_y[idx])
            if out.aux_loss is not None:
                loss = loss + out.aux_loss
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            num_batches += 1

        current_lr = float(optimizer.param_groups[0]["lr"])
        avg_train_loss = total_loss / max(num_batches, 1)
        val_m, gate_m, _, _, _ = evaluate_tensors(
            model, val_u, val_i, val_t, val_y, eval_bsz, ds_cfg["num_topics"]
        )
        history.append(
            {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": round(avg_train_loss, 6),
                "val": val_m,
                "gate": gate_m,
            }
        )
        if "mean_gate_weights" in gate_m:
            gate_history_list.append(np.asarray(gate_m["mean_gate_weights"], dtype=np.float32))

        val_auc = val_m["mean_auc"]
        if lr_sched is not None:
            if isinstance(lr_sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                if not np.isnan(val_auc):
                    lr_sched.step(val_auc)
            else:
                lr_sched.step()

        if not np.isnan(val_auc) and val_auc > best_val_auc + min_delta:
            best_val_auc = val_auc
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_m,
                    "config": run_config,
                },
                ckpt_path,
            )
        else:
            # Always ensure at least one checkpoint exists on epoch 1
            if not ckpt_path.exists() and not np.isnan(val_auc):
                best_val_auc = val_auc
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "val_metrics": val_m,
                        "config": run_config,
                    },
                    ckpt_path,
                )
            epochs_no_improve += 1
            if patience > 0 and epochs_no_improve >= patience:
                early_stopped = True
                stopped_epoch = epoch
                break

    if not early_stopped:
        stopped_epoch = epochs

    # Load best checkpoint for final test evaluation
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

    test_m, test_gate_m, test_topic_gate, test_labels, test_probs = evaluate_tensors(
        model, test_u, test_i, test_t, test_y, eval_bsz, ds_cfg["num_topics"]
    )
    comparable_m = compute_comparable_subset_auc(
        train_user_ids=splits["train"]["user_id"],
        train_labels=splits["train"]["labels"],
        test_user_ids=splits["test"]["user_id"],
        test_labels=test_labels,
        test_probs=test_probs,
        num_users=ds_cfg["num_users"],
    )

    test_summary = {
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "early_stopped": early_stopped,
        "best_val_mean_auc": best_val_auc,
        "test": test_m,
        "gate": test_gate_m,
        "comparable_subset": comparable_m,
    }

    with (run_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    with (run_dir / "test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(test_summary, f, indent=2, ensure_ascii=False)

    # Save structured gate weight arrays and optional evolution plot
    if gate_history_list:
        gate_hist_arr = np.stack(gate_history_list, axis=0)  # (epochs+1, T, E)
        npz_payload: dict[str, np.ndarray] = {"epochs_gate_weights": gate_hist_arr}
        if test_topic_gate is not None:
            npz_payload["test_topic_gate_weights"] = test_topic_gate.astype(np.float32)
        np.savez_compressed(run_dir / "gate_weights_history.npz", **npz_payload)

        if save_plot:
            plot_gate_evolution(
                gate_history=gate_hist_arr,
                epochs=[h["epoch"] for h in history],
                val_aucs=[h["val"]["mean_auc"] for h in history],
                jsds=[h["gate"]["task_gate_jsd"] for h in history],
                entropies=[float(np.mean(h["gate"]["mean_gate_entropy"])) for h in history],
                model_name=f"{model_name} (lr={lr:g}, wd={weight_decay:g})",
                dataset_name=dataset_name,
                out_path=run_dir / "gate_evolution.png",
            )

    jsd_str = (
        f" | gate_jsd={test_gate_m['task_gate_jsd']:.4f} | "
        f"gate_ent={float(np.mean(test_gate_m['mean_gate_entropy'])):.4f}"
        if test_gate_m
        else ""
    )
    print(
        f"[DONE] {model_name:14s} @ {dataset_name:18s} | lr={lr:<5g} wd={weight_decay:<5g} s={seed} | "
        f"ep={best_epoch:2d} | auc={test_m['mean_auc']:.4f}{jsd_str}",
        flush=True,
    )
    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MoE Two-Tower models and record per-task softmax gate weight evolution."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to dataset directory (e.g. data/corr_neg).",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_REGISTRY.keys()),
        help="One or more model names to train.",
    )
    group.add_argument(
        "--all-models",
        action="store_true",
        help="Train all registered models (shared_bottom + 9 MoE generations).",
    )
    parser.add_argument("--output-root", type=str, default="experiments/runs")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument(
        "--scheduler",
        type=str,
        choices=["plateau", "cosine", "none"],
        default="plateau",
    )
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--lr-patience", type=int, default=2)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--tower-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--num-spec-experts", type=int, default=2)
    parser.add_argument("--num-shared-experts", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[Path]:
    args = parse_args(argv)
    model_names = list(MODEL_REGISTRY.keys()) if args.all_models else args.models
    run_dirs: list[Path] = []
    for name in model_names:
        run_dir = train_one_run(
            model_name=name,
            dataset_dir=args.dataset,
            output_root=args.output_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            min_delta=args.min_delta,
            scheduler=args.scheduler,
            lr_factor=args.lr_factor,
            lr_patience=args.lr_patience,
            embed_dim=args.embed_dim,
            tower_dim=args.tower_dim,
            hidden_dim=args.hidden_dim,
            num_experts=args.num_experts,
            num_spec_experts=args.num_spec_experts,
            num_shared_experts=args.num_shared_experts,
            seed=args.seed,
            device_str=args.device,
        )
        run_dirs.append(run_dir)
    return run_dirs


if __name__ == "__main__":
    main()

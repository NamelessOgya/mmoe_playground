from __future__ import annotations

import argparse
import time
from pathlib import Path

from dataset_generation import load_dataset
from experiments.compare import summarize_runs
from experiments.train import train_one_run
from models import MODEL_REGISTRY

DEFAULT_DATASETS = [
    "corr_high",
    "corr_zero",
    "corr_neg",
    "imbalanced_pr",
    "hierarchical_4task",
    "stem_comparable",
]
DEFAULT_LRS = [5e-4, 1.5e-3, 5e-3]
DEFAULT_WDS = [1e-3, 1e-2, 1e-1]
DEFAULT_SEEDS = [42, 43, 44]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch sweep runner across datasets, models, lr, weight_decay, and seeds."
    )
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--output-root", type=str, default="experiments/runs")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--models", nargs="+", default=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--lrs", nargs="+", type=float, default=DEFAULT_LRS)
    parser.add_argument("--weight-decays", nargs="+", type=float, default=DEFAULT_WDS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2048)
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
    parser.add_argument(
        "--plot-all",
        action="store_true",
        help="Generate gate_evolution.png for every seed (default: first seed per HP combo).",
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Re-run even if test_metrics.json already exists.",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip writing summary CSVs (useful when running parallel workers).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    data_root = Path(args.data_root)
    output_root = Path(args.output_root)

    total_runs = (
        len(args.datasets)
        * len(args.models)
        * len(args.lrs)
        * len(args.weight_decays)
        * len(args.seeds)
    )
    print(
        f"=== Starting Batch Sweep ===\n"
        f"Datasets ({len(args.datasets)}): {args.datasets}\n"
        f"Models   ({len(args.models)}): {args.models}\n"
        f"LRs      ({len(args.lrs)}): {args.lrs}\n"
        f"WDs      ({len(args.weight_decays)}): {args.weight_decays}\n"
        f"Seeds    ({len(args.seeds)}): {args.seeds}\n"
        f"Epochs={args.epochs} | Patience={args.patience} | Scheduler={args.scheduler} | "
        f"BatchSize={args.batch_size} | Total runs={total_runs}\n",
        flush=True,
    )

    completed = 0
    executed = 0
    t0 = time.perf_counter()

    for ds_name in args.datasets:
        ds_dir = data_root / ds_name
        if not ds_dir.exists():
            print(f"[WARN] Dataset directory not found: {ds_dir}, skipping.", flush=True)
            continue

        preloaded = load_dataset(ds_dir)
        print(f"\n--- Dataset: {ds_name} ---", flush=True)

        for model_name in args.models:
            for lr in args.lrs:
                for wd in args.weight_decays:
                    for seed_idx, seed in enumerate(args.seeds):
                        run_dir_name = f"{model_name}_lr{lr:g}_wd{wd:g}_seed{seed}"
                        target_metrics = output_root / ds_name / run_dir_name / "test_metrics.json"
                        if not args.no_skip_existing and target_metrics.exists():
                            completed += 1
                            continue

                        save_plot = args.plot_all or (seed_idx == 0)
                        train_one_run(
                            model_name=model_name,
                            dataset_dir=ds_dir,
                            output_root=output_root,
                            run_name=run_dir_name,
                            epochs=args.epochs,
                            batch_size=args.batch_size,
                            lr=lr,
                            weight_decay=wd,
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
                            seed=seed,
                            save_plot=save_plot,
                            skip_existing=(not args.no_skip_existing),
                            preloaded_data=preloaded,
                        )
                        completed += 1
                        executed += 1

                        if executed % 30 == 0:
                            elapsed = time.perf_counter() - t0
                            rate = elapsed / executed
                            remaining = (total_runs - completed) * rate
                            print(
                                f"[PROGRESS] {completed}/{total_runs} "
                                f"({100.0 * completed / total_runs:.1f}%) | "
                                f"avg={rate:.2f}s/run | ETA={remaining / 60:.1f} min",
                                flush=True,
                            )

        # Refresh summary CSVs after every dataset unless disabled for parallel workers
        if not args.no_summary:
            summarize_runs(output_root, output_root / "summary.csv")
            print(f"[SUMMARY] Updated CSVs after dataset '{ds_name}'.", flush=True)

    total_elapsed = time.perf_counter() - t0
    print(
        f"\n=== Batch Sweep Completed: {completed}/{total_runs} runs "
        f"(executed={executed}) in {total_elapsed / 60:.1f} min ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

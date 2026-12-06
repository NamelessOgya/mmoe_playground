from __future__ import annotations

import argparse
from pathlib import Path

from .config import DatasetConfig, PRESET_CONFIGS, get_preset_config
from .generator import generate_dataset, save_dataset


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic Two-Tower multi-task datasets into ./data."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--preset",
        type=str,
        choices=sorted(PRESET_CONFIGS.keys()),
        help="Name of a built-in preset scenario.",
    )
    group.add_argument(
        "--all-presets",
        action="store_true",
        help="Generate all built-in preset scenarios.",
    )
    group.add_argument(
        "--config",
        type=str,
        help="Path to a YAML DatasetConfig file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data",
        help="Root output directory (default: ./data).",
    )
    parser.add_argument("--num-samples", type=int, default=None, help="Override num_samples.")
    parser.add_argument("--num-users", type=int, default=None, help="Override num_users.")
    parser.add_argument("--num-items", type=int, default=None, help="Override num_items.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    return parser.parse_args(argv)


def run_cli(argv: list[str] | None = None) -> list[Path]:
    args = parse_args(argv)
    output_root = Path(args.output_dir)
    overrides = {
        "num_samples": args.num_samples,
        "num_users": args.num_users,
        "num_items": args.num_items,
        "seed": args.seed,
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}

    configs: list[DatasetConfig] = []
    if args.all_presets:
        for name in sorted(PRESET_CONFIGS.keys()):
            configs.append(get_preset_config(name, **overrides))
    elif args.preset:
        configs.append(get_preset_config(args.preset, **overrides))
    elif args.config:
        cfg = DatasetConfig.from_yaml(args.config)
        if overrides:
            params = cfg.to_dict()
            params.update(overrides)
            cfg = DatasetConfig(**params)
        configs.append(cfg)
    else:
        configs.append(get_preset_config("corr_neg", **overrides))

    saved_paths: list[Path] = []
    for cfg in configs:
        dataset = generate_dataset(cfg)
        out_path = save_dataset(dataset, output_root / cfg.name)
        saved_paths.append(out_path)
        emp_pr = [round(x, 5) for x in dataset.metadata["empirical_positive_rates"]["overall"]]
        print(
            f"[OK] Saved '{cfg.name}' -> {out_path} | "
            f"samples={cfg.num_samples} | target_pr={cfg.positive_rates} | emp_pr={emp_pr}"
        )
    return saved_paths


if __name__ == "__main__":
    run_cli()

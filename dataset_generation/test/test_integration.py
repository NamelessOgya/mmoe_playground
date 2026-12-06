from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dataset_generation.config import DatasetConfig, get_preset_config
from dataset_generation.generate import run_cli
from dataset_generation.generator import generate_dataset, load_dataset, save_dataset


class TestDatasetGenerationIntegration(unittest.TestCase):
    def test_end_to_end_save_load_and_reproducibility(self) -> None:
        cfg = get_preset_config(
            "corr_neg", num_users=400, num_items=200, num_samples=20_000, seed=123
        )
        ds1 = generate_dataset(cfg)
        ds2 = generate_dataset(cfg)

        # Bitwise reproducibility for identical seed
        for split in ("train", "val", "test"):
            for key in ds1.splits[split]:
                np.testing.assert_array_equal(ds1.splits[split][key], ds2.splits[split][key])

        # Different seed produces different samples
        cfg_other = get_preset_config(
            "corr_neg", num_users=400, num_items=200, num_samples=20_000, seed=999
        )
        ds_other = generate_dataset(cfg_other)
        self.assertFalse(np.array_equal(ds1.splits["train"]["labels"], ds_other.splits["train"]["labels"]))

        # Save & load roundtrip + PyTorch tensor compatibility
        with tempfile.TemporaryDirectory() as tmpdir:
            saved_dir = save_dataset(ds1, Path(tmpdir) / cfg.name)
            self.assertTrue((saved_dir / "train.npz").exists())
            self.assertTrue((saved_dir / "val.npz").exists())
            self.assertTrue((saved_dir / "test.npz").exists())
            self.assertTrue((saved_dir / "metadata.json").exists())

            splits, meta = load_dataset(saved_dir)
            self.assertEqual(meta["config"]["name"], "corr_neg")
            for split in ("train", "val", "test"):
                for key in ds1.splits[split]:
                    np.testing.assert_array_equal(splits[split][key], ds1.splits[split][key])

            # Verify direct conversion to PyTorch tensors
            u_t = torch.from_numpy(splits["train"]["user_id"])
            y_t = torch.from_numpy(splits["train"]["labels"]).float()
            self.assertEqual(u_t.dtype, torch.int64)
            self.assertEqual(y_t.shape[1], 2)

    def test_zero_pair_leakage_across_splits(self) -> None:
        cfg = get_preset_config(
            "corr_high", num_users=500, num_items=300, num_samples=25_000, seed=7
        )
        ds = generate_dataset(cfg)
        pair_sets = {}
        for split in ("train", "val", "test"):
            u = ds.splits[split]["user_id"].tolist()
            i = ds.splits[split]["item_id"].tolist()
            pairs = set(zip(u, i))
            self.assertEqual(len(pairs), len(u))
            pair_sets[split] = pairs

        self.assertEqual(len(pair_sets["train"] & pair_sets["val"]), 0)
        self.assertEqual(len(pair_sets["train"] & pair_sets["test"]), 0)
        self.assertEqual(len(pair_sets["val"] & pair_sets["test"]), 0)
        self.assertGreater(ds.metadata["warm_start_coverage_test"]["user"], 0.99)
        self.assertGreater(ds.metadata["warm_start_coverage_test"]["item"], 0.99)

    def test_statistical_targets_across_presets(self) -> None:
        # 1. Correlation sweep & imbalanced PR & 4-task hierarchy
        for preset_name in ("corr_high", "corr_zero", "corr_neg", "imbalanced_pr", "hierarchical_4task"):
            cfg = get_preset_config(
                preset_name, num_users=800, num_items=400, num_samples=50_000, seed=42
            )
            ds = generate_dataset(cfg)
            emp_corr = np.asarray(ds.metadata["empirical_latent_correlation"])
            target_corr = np.asarray(cfg.correlation_matrix)
            np.testing.assert_allclose(
                emp_corr,
                target_corr,
                atol=0.03,
                err_msg=f"Latent correlation mismatch for preset {preset_name}",
            )

            emp_pr = ds.metadata["empirical_positive_rates"]["overall"]
            for target_r, actual_r in zip(cfg.positive_rates, emp_pr):
                tol = max(0.01, target_r * 0.25)
                self.assertAlmostEqual(
                    actual_r,
                    target_r,
                    delta=tol,
                    msg=f"Positive rate mismatch for preset {preset_name}",
                )

    def test_stem_comparable_and_optional_features(self) -> None:
        cfg = get_preset_config(
            "stem_comparable",
            num_users=500,
            num_items=300,
            num_samples=30_000,
            dense_feature_dim=8,
            seed=11,
        )
        ds = generate_dataset(cfg)
        self.assertIn("u_dense", ds.splits["train"])
        self.assertIn("i_dense", ds.splits["train"])
        self.assertEqual(ds.splits["train"]["u_dense"].shape[1], 8)
        self.assertEqual(ds.splits["train"]["u_dense"].dtype, np.float32)

        comp = ds.metadata["comparable_stats"]
        self.assertGreater(comp["active_users"], 0)
        self.assertGreater(comp["comparable_user_ratio"], 0.1)

    def test_probit_and_cascade_end_to_end(self) -> None:
        cfg = DatasetConfig(
            name="probit_cascade",
            num_users=400,
            num_items=200,
            num_samples=20_000,
            num_tasks=2,
            correlation_matrix=[[1.0, 0.6], [0.6, 1.0]],
            positive_rates=[0.20, 0.04],
            binarization="probit",
            cascade_parent=[None, 0],
            seed=19,
        )
        ds = generate_dataset(cfg)
        for split in ("train", "val", "test"):
            y = ds.splits[split]["labels"]
            violations = int(((y[:, 1] == 1) & (y[:, 0] == 0)).sum())
            self.assertEqual(violations, 0)
        overall_pr = ds.metadata["empirical_positive_rates"]["overall"]
        self.assertAlmostEqual(overall_pr[0], 0.20, delta=0.005)
        self.assertAlmostEqual(overall_pr[1], 0.04, delta=0.005)

    def test_cli_generates_files_to_output_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            saved = run_cli(
                [
                    "--preset",
                    "imbalanced_pr",
                    "--output-dir",
                    tmpdir,
                    "--num-users",
                    "200",
                    "--num-items",
                    "100",
                    "--num-samples",
                    "5000",
                    "--seed",
                    "5",
                ]
            )
            self.assertEqual(len(saved), 1)
            out_dir = Path(tmpdir) / "imbalanced_pr"
            self.assertEqual(saved[0], out_dir)
            for fname in ("train.npz", "val.npz", "test.npz", "metadata.json"):
                self.assertTrue((out_dir / fname).exists())


if __name__ == "__main__":
    unittest.main()

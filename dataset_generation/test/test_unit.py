from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from scipy.special import expit

from dataset_generation.config import DatasetConfig, get_preset_config
from dataset_generation.generator import (
    apply_correlation,
    binarize_logistic,
    binarize_probit,
    calibrate_logistic_bias,
    compute_nonlinear_base_scores,
    sample_unique_pairs,
    split_indices,
    validate_and_cholesky,
)


class TestDatasetConfig(unittest.TestCase):
    def test_valid_default_config(self) -> None:
        cfg = DatasetConfig()
        self.assertEqual(cfg.num_tasks, 2)
        self.assertEqual(cfg.signal_strengths, [2.0, 2.0])
        self.assertEqual(cfg.cascade_parent, [None, None])

    def test_invalid_correlation_matrix_rejected(self) -> None:
        # Non-symmetric
        with self.assertRaises(ValueError):
            DatasetConfig(correlation_matrix=[[1.0, 0.5], [0.2, 1.0]])
        # Non-unit diagonal
        with self.assertRaises(ValueError):
            DatasetConfig(correlation_matrix=[[2.0, 0.5], [0.5, 1.0]])
        # Not positive definite (|rho| >= 1)
        with self.assertRaises(ValueError):
            DatasetConfig(correlation_matrix=[[1.0, 1.0], [1.0, 1.0]])
        with self.assertRaises(ValueError):
            DatasetConfig(correlation_matrix=[[1.0, 1.2], [1.2, 1.0]])

    def test_invalid_positive_rates_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DatasetConfig(positive_rates=[0.0, 0.2])
        with self.assertRaises(ValueError):
            DatasetConfig(positive_rates=[0.2, 1.0])
        with self.assertRaises(ValueError):
            DatasetConfig(positive_rates=[0.2])

    def test_invalid_cascade_rejected(self) -> None:
        # Child PR >= Parent PR
        with self.assertRaises(ValueError):
            DatasetConfig(positive_rates=[0.1, 0.2], cascade_parent=[None, 0])
        # Parent index >= task index
        with self.assertRaises(ValueError):
            DatasetConfig(positive_rates=[0.2, 0.1], cascade_parent=[1, None])

    def test_invalid_split_ratios_and_sample_count(self) -> None:
        with self.assertRaises(ValueError):
            DatasetConfig(train_ratio=0.7, val_ratio=0.1, test_ratio=0.1)
        with self.assertRaises(ValueError):
            DatasetConfig(num_users=10, num_items=10, num_samples=101)

    def test_yaml_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "cfg.yaml"
            raw = {
                "name": "yaml_test",
                "num_users": 50,
                "num_items": 40,
                "num_samples": 500,
                "num_tasks": 2,
                "correlation_matrix": [[1.0, -0.4], [-0.4, 1.0]],
                "positive_rates": [0.3, 0.1],
            }
            with yaml_path.open("w", encoding="utf-8") as f:
                yaml.safe_dump(raw, f)
            cfg = DatasetConfig.from_yaml(yaml_path)
            self.assertEqual(cfg.name, "yaml_test")
            self.assertEqual(cfg.positive_rates, [0.3, 0.1])

    def test_unknown_preset_raises(self) -> None:
        with self.assertRaises(KeyError):
            get_preset_config("does_not_exist")


class TestGeneratorPrimitives(unittest.TestCase):
    def test_validate_and_cholesky(self) -> None:
        sigma = np.array(
            [
                [1.0, 0.8, -0.2, -0.2],
                [0.8, 1.0, -0.2, -0.2],
                [-0.2, -0.2, 1.0, 0.8],
                [-0.2, -0.2, 0.8, 1.0],
            ]
        )
        chol = validate_and_cholesky(sigma)
        np.testing.assert_allclose(chol @ chol.T, sigma, atol=1e-10)

    def test_sample_unique_pairs_small_and_large_space(self) -> None:
        rng = np.random.default_rng(0)
        # Small space path (total_pairs <= 5M)
        u, i = sample_unique_pairs(100, 50, 1000, rng)
        self.assertEqual(len(u), 1000)
        self.assertEqual(len(set(zip(u.tolist(), i.tolist()))), 1000)
        self.assertTrue((u >= 0).all() and (u < 100).all())
        self.assertTrue((i >= 0).all() and (i < 50).all())

        # Large space path (total_pairs > 5M)
        u_lg, i_lg = sample_unique_pairs(3000, 3000, 2000, rng)
        self.assertEqual(len(u_lg), 2000)
        self.assertEqual(len(set(zip(u_lg.tolist(), i_lg.tolist()))), 2000)
        self.assertTrue((u_lg >= 0).all() and (u_lg < 3000).all())
        self.assertTrue((i_lg >= 0).all() and (i_lg < 3000).all())

    def test_compute_nonlinear_base_scores_standardized(self) -> None:
        rng = np.random.default_rng(1)
        u_lat = rng.normal(0.0, 1.0, size=(200, 2, 16))
        i_lat = rng.normal(0.0, 1.0, size=(100, 2, 16))
        u_ids, i_ids = sample_unique_pairs(200, 100, 5000, rng)
        topics = rng.integers(0, 4, size=5000)

        scores = compute_nonlinear_base_scores(
            u_lat, i_lat, u_ids, i_ids, topics, num_topics=4, num_sin_terms=2, sin_amplitude=0.5, rng=rng
        )
        self.assertEqual(scores.shape, (5000, 2))
        np.testing.assert_allclose(scores.mean(axis=0), [0.0, 0.0], atol=1e-10)
        np.testing.assert_allclose(scores.std(axis=0), [1.0, 1.0], atol=1e-10)

    def test_apply_correlation_matches_target(self) -> None:
        rng = np.random.default_rng(2)
        base = rng.normal(0.0, 1.0, size=(50_000, 3))
        base = (base - base.mean(axis=0)) / base.std(axis=0)
        sigma = np.array(
            [
                [1.0, 0.7, -0.3],
                [0.7, 1.0, 0.1],
                [-0.3, 0.1, 1.0],
            ]
        )
        chol = validate_and_cholesky(sigma)
        z = apply_correlation(base, chol)
        emp_corr = np.corrcoef(z, rowvar=False)
        np.testing.assert_allclose(emp_corr, sigma, atol=0.02)

    def test_calibrate_logistic_bias_accuracy(self) -> None:
        rng = np.random.default_rng(3)
        scaled = 2.0 * rng.normal(0.0, 1.0, size=50_000)
        for target_rate in (0.005, 0.05, 0.2, 0.5, 0.85):
            bias = calibrate_logistic_bias(scaled, target_rate)
            mean_prob = float(expit(scaled + bias).mean())
            self.assertAlmostEqual(mean_prob, target_rate, delta=1e-5)

    def test_binarize_logistic_and_cascade(self) -> None:
        rng = np.random.default_rng(4)
        z = rng.normal(0.0, 1.0, size=(80_000, 2))
        labels, probs, biases = binarize_logistic(
            z,
            signal_strengths=[2.0, 2.0],
            positive_rates=[0.25, 0.05],
            rng=rng,
            cascade_parent=[None, 0],
        )
        self.assertEqual(len(biases), 2)
        self.assertAlmostEqual(float(labels[:, 0].mean()), 0.25, delta=0.01)
        self.assertAlmostEqual(float(labels[:, 1].mean()), 0.05, delta=0.005)
        # Strict cascade: wherever task 1 is 1, task 0 must be 1
        violations = int(((labels[:, 1] == 1) & (labels[:, 0] == 0)).sum())
        self.assertEqual(violations, 0)
        self.assertEqual(probs[labels[:, 0] == 0, 1].sum(), 0.0)

    def test_binarize_probit_and_cascade(self) -> None:
        rng = np.random.default_rng(5)
        z = rng.normal(0.0, 1.0, size=(50_000, 2))
        labels, thresholds = binarize_probit(
            z,
            noise_std=0.5,
            positive_rates=[0.20, 0.04],
            rng=rng,
            cascade_parent=[None, 0],
        )
        self.assertEqual(len(thresholds), 2)
        self.assertAlmostEqual(float(labels[:, 0].mean()), 0.20, delta=0.002)
        self.assertAlmostEqual(float(labels[:, 1].mean()), 0.04, delta=0.002)
        violations = int(((labels[:, 1] == 1) & (labels[:, 0] == 0)).sum())
        self.assertEqual(violations, 0)

    def test_split_indices_partition(self) -> None:
        rng = np.random.default_rng(6)
        splits = split_indices(1000, 0.8, 0.1, rng)
        self.assertEqual(len(splits["train"]), 800)
        self.assertEqual(len(splits["val"]), 100)
        self.assertEqual(len(splits["test"]), 100)
        merged = np.concatenate([splits["train"], splits["val"], splits["test"]])
        self.assertEqual(len(np.unique(merged)), 1000)


if __name__ == "__main__":
    unittest.main()

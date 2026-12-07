from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml


@dataclass
class DatasetConfig:
    """Configuration for synthetic Two-Tower multi-task dataset generation."""

    name: str = "default"
    num_users: int = 2000
    num_items: int = 1000
    num_topics: int = 8
    num_samples: int = 400_000
    latent_dim: int = 16
    num_tasks: int = 2
    correlation_matrix: list[list[float]] = field(
        default_factory=lambda: [[1.0, 0.5], [0.5, 1.0]]
    )
    positive_rates: list[float] = field(default_factory=lambda: [0.2, 0.2])
    signal_strengths: list[float] | None = None
    binarization: Literal["logistic", "probit"] = "logistic"
    probit_noise_std: float = 0.5
    num_sin_terms: int = 2
    sin_amplitude: float = 0.5
    dense_feature_dim: int = 0
    dense_noise_std: float = 0.3
    cascade_parent: list[int | None] | None = None
    entity_bias_std: float = 0.0
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42

    def __post_init__(self) -> None:
        if self.signal_strengths is None:
            self.signal_strengths = [2.0] * self.num_tasks
        if self.cascade_parent is None:
            self.cascade_parent = [None] * self.num_tasks
        self.validate()

    def validate(self) -> None:
        if self.num_users <= 0 or self.num_items <= 0 or self.num_topics <= 0:
            raise ValueError("num_users, num_items, and num_topics must be positive.")
        if self.num_samples <= 0:
            raise ValueError("num_samples must be positive.")
        if self.num_samples > self.num_users * self.num_items:
            raise ValueError(
                f"num_samples ({self.num_samples}) exceeds total unique pairs "
                f"({self.num_users * self.num_items})."
            )
        if self.latent_dim <= 0:
            raise ValueError("latent_dim must be positive.")
        if self.num_tasks <= 0:
            raise ValueError("num_tasks must be positive.")

        corr = np.asarray(self.correlation_matrix, dtype=np.float64)
        if corr.shape != (self.num_tasks, self.num_tasks):
            raise ValueError(
                f"correlation_matrix shape {corr.shape} does not match "
                f"({self.num_tasks}, {self.num_tasks})."
            )
        if not np.allclose(corr, corr.T, atol=1e-8):
            raise ValueError("correlation_matrix must be symmetric.")
        if not np.allclose(np.diag(corr), 1.0, atol=1e-8):
            raise ValueError("correlation_matrix diagonal entries must be 1.0.")
        try:
            np.linalg.cholesky(corr)
        except np.linalg.LinAlgError as exc:
            raise ValueError("correlation_matrix must be positive definite.") from exc

        if len(self.positive_rates) != self.num_tasks:
            raise ValueError("positive_rates length must match num_tasks.")
        for idx, rate in enumerate(self.positive_rates):
            if not (0.0 < rate < 1.0):
                raise ValueError(
                    f"positive_rates[{idx}]={rate} must be strictly between 0 and 1."
                )

        assert self.signal_strengths is not None
        if len(self.signal_strengths) != self.num_tasks:
            raise ValueError("signal_strengths length must match num_tasks.")
        for idx, gamma in enumerate(self.signal_strengths):
            if gamma <= 0.0:
                raise ValueError(f"signal_strengths[{idx}]={gamma} must be positive.")

        if self.binarization not in ("logistic", "probit"):
            raise ValueError("binarization must be 'logistic' or 'probit'.")
        if self.probit_noise_std < 0.0:
            raise ValueError("probit_noise_std must be non-negative.")
        if self.num_sin_terms < 0:
            raise ValueError("num_sin_terms must be non-negative.")
        if self.dense_feature_dim < 0:
            raise ValueError("dense_feature_dim must be non-negative.")
        if self.entity_bias_std < 0.0:
            raise ValueError("entity_bias_std must be non-negative.")

        assert self.cascade_parent is not None
        if len(self.cascade_parent) != self.num_tasks:
            raise ValueError("cascade_parent length must match num_tasks.")
        for task_idx, parent_idx in enumerate(self.cascade_parent):
            if parent_idx is not None:
                if not (0 <= parent_idx < task_idx):
                    raise ValueError(
                        f"cascade_parent[{task_idx}]={parent_idx} must refer to an "
                        "earlier task index (0 <= parent < task_idx)."
                    )
                if self.positive_rates[task_idx] >= self.positive_rates[parent_idx]:
                    raise ValueError(
                        f"Cascade child task {task_idx} positive_rate "
                        f"({self.positive_rates[task_idx]}) must be smaller than "
                        f"parent task {parent_idx} positive_rate "
                        f"({self.positive_rates[parent_idx]})."
                    )

        ratio_sum = self.train_ratio + self.val_ratio + self.test_ratio
        if not np.isclose(ratio_sum, 1.0, atol=1e-6):
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must sum to 1.0 (got {ratio_sum})."
            )
        if self.train_ratio <= 0 or self.val_ratio < 0 or self.test_ratio < 0:
            raise ValueError("Split ratios must be non-negative with train_ratio > 0.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DatasetConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid YAML config in {path}: expected mapping.")
        return cls(**raw)


PRESET_CONFIGS: dict[str, dict[str, Any]] = {
    "corr_high": {
        "name": "corr_high",
        "num_tasks": 2,
        "correlation_matrix": [[1.0, 0.8], [0.8, 1.0]],
        "positive_rates": [0.2, 0.2],
    },
    "corr_zero": {
        "name": "corr_zero",
        "num_tasks": 2,
        "correlation_matrix": [[1.0, 0.0], [0.0, 1.0]],
        "positive_rates": [0.2, 0.2],
    },
    "corr_neg": {
        "name": "corr_neg",
        "num_tasks": 2,
        "correlation_matrix": [[1.0, -0.5], [-0.5, 1.0]],
        "positive_rates": [0.2, 0.2],
    },
    "imbalanced_pr": {
        "name": "imbalanced_pr",
        "num_tasks": 2,
        "correlation_matrix": [[1.0, 0.3], [0.3, 1.0]],
        "positive_rates": [0.20, 0.005],
    },
    "hierarchical_4task": {
        "name": "hierarchical_4task",
        "num_tasks": 4,
        "correlation_matrix": [
            [1.0, 0.8, -0.2, -0.2],
            [0.8, 1.0, -0.2, -0.2],
            [-0.2, -0.2, 1.0, 0.8],
            [-0.2, -0.2, 0.8, 1.0],
        ],
        "positive_rates": [0.20, 0.05, 0.15, 0.02],
        "signal_strengths": [2.0, 2.0, 2.0, 2.0],
    },
    "stem_comparable": {
        "name": "stem_comparable",
        "num_tasks": 2,
        "correlation_matrix": [[1.0, -0.3], [-0.3, 1.0]],
        "positive_rates": [0.2, 0.2],
        "entity_bias_std": 0.8,
    },
}


def get_preset_config(preset_name: str, **overrides: Any) -> DatasetConfig:
    if preset_name not in PRESET_CONFIGS:
        available = ", ".join(sorted(PRESET_CONFIGS.keys()))
        raise KeyError(f"Unknown preset '{preset_name}'. Available: {available}")
    params = dict(PRESET_CONFIGS[preset_name])
    params.update({k: v for k, v in overrides.items() if v is not None})
    return DatasetConfig(**params)

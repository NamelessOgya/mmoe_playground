from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit

from .config import DatasetConfig


@dataclass
class GeneratedDataset:
    """In-memory container for a generated multi-task Two-Tower dataset."""

    config: DatasetConfig
    splits: dict[str, dict[str, np.ndarray]]
    metadata: dict[str, Any]


def validate_and_cholesky(corr_matrix: np.ndarray) -> np.ndarray:
    """Validate correlation matrix and return its lower-triangular Cholesky factor L."""
    corr = np.asarray(corr_matrix, dtype=np.float64)
    if corr.ndim != 2 or corr.shape[0] != corr.shape[1]:
        raise ValueError("corr_matrix must be a square 2D array.")
    if not np.allclose(corr, corr.T, atol=1e-8):
        raise ValueError("corr_matrix must be symmetric.")
    if not np.allclose(np.diag(corr), 1.0, atol=1e-8):
        raise ValueError("corr_matrix diagonal entries must be 1.0.")
    return np.linalg.cholesky(corr)


def sample_unique_pairs(
    num_users: int,
    num_items: int,
    num_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample unique (user_id, item_id) pairs without replacement."""
    total_pairs = num_users * num_items
    if num_samples > total_pairs:
        raise ValueError(
            f"Cannot sample {num_samples} unique pairs from {total_pairs} possibilities."
        )

    # Direct sampling without replacement when pair space is moderately sized
    if total_pairs <= 5_000_000:
        flat_idx = rng.choice(total_pairs, size=num_samples, replace=False)
        user_ids = (flat_idx // num_items).astype(np.int64)
        item_ids = (flat_idx % num_items).astype(np.int64)
        return user_ids, item_ids

    # Oversample + deduplicate loop for very large (num_users * num_items)
    collected: list[np.ndarray] = []
    seen_count = 0
    unique_flat = np.empty(0, dtype=np.int64)
    while seen_count < num_samples:
        remaining = num_samples - seen_count
        draw_size = max(int(remaining * 1.2), 1024)
        u = rng.integers(0, num_users, size=draw_size, dtype=np.int64)
        i = rng.integers(0, num_items, size=draw_size, dtype=np.int64)
        flat = u * num_items + i
        if unique_flat.size == 0:
            unique_flat = np.unique(flat)
        else:
            unique_flat = np.union1d(unique_flat, flat)
        seen_count = unique_flat.size

    rng.shuffle(unique_flat)
    selected = unique_flat[:num_samples]
    user_ids = (selected // num_items).astype(np.int64)
    item_ids = (selected % num_items).astype(np.int64)
    return user_ids, item_ids


def compute_nonlinear_base_scores(
    user_latents: np.ndarray,
    item_latents: np.ndarray,
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    topic_ids: np.ndarray,
    num_topics: int,
    num_sin_terms: int,
    sin_amplitude: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute standardized independent base scores s_1..s_T with topic-dependent nonlinearity.

    Args:
        user_latents: shape (num_users, num_tasks, latent_dim)
        item_latents: shape (num_items, num_tasks, latent_dim)
        user_ids: shape (num_samples,)
        item_ids: shape (num_samples,)
        topic_ids: shape (num_samples,)
    Returns:
        Standardized base scores of shape (num_samples, num_tasks).
    """
    num_samples = user_ids.shape[0]
    num_tasks = user_latents.shape[1]
    latent_dim = user_latents.shape[2]
    scale = 1.0 / np.sqrt(latent_dim)

    scores = np.empty((num_samples, num_tasks), dtype=np.float64)

    if num_sin_terms > 0:
        # Task-basis- and topic-specific frequency, phase, and signed amplitude per sin term
        sin_a = rng.uniform(
            -sin_amplitude, sin_amplitude, size=(num_tasks, num_topics, num_sin_terms)
        )
        sin_alpha = rng.uniform(0.5, 2.5, size=(num_tasks, num_topics, num_sin_terms))
        sin_beta = rng.uniform(-np.pi, np.pi, size=(num_tasks, num_topics, num_sin_terms))

    for k in range(num_tasks):
        u_k = user_latents[user_ids, k, :]  # (N, d)
        v_k = item_latents[item_ids, k, :]  # (N, d)
        dot = np.einsum("nd,nd->n", u_k, v_k) * scale
        val = dot.copy()
        if num_sin_terms > 0:
            for m in range(num_sin_terms):
                a_m = sin_a[k, topic_ids, m]
                alpha_m = sin_alpha[k, topic_ids, m]
                beta_m = sin_beta[k, topic_ids, m]
                val += a_m * np.sin(alpha_m * dot + beta_m)
        mean = val.mean()
        std = val.std()
        if std < 1e-12:
            raise RuntimeError(f"Degenerate base score variance for task basis {k}.")
        scores[:, k] = (val - mean) / std

    return scores


def apply_correlation(base_scores: np.ndarray, cholesky_l: np.ndarray) -> np.ndarray:
    """Transform independent standardized scores into correlated latent scores z = L s."""
    return base_scores @ cholesky_l.T


def calibrate_logistic_bias(
    scaled_logits: np.ndarray,
    target_rate: float,
    tol: float = 1e-6,
    max_iter: int = 60,
) -> float:
    """Find scalar bias b via binary search such that mean(sigmoid(scaled_logits + b)) == target_rate."""
    if not (0.0 < target_rate < 1.0):
        raise ValueError(f"target_rate must be in (0, 1), got {target_rate}.")

    low, high = -30.0, 30.0
    # Expand brackets if extreme logits require it
    while float(expit(scaled_logits + low).mean()) > target_rate:
        low *= 2.0
    while float(expit(scaled_logits + high).mean()) < target_rate:
        high *= 2.0

    mid = 0.0
    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        mean_prob = float(expit(scaled_logits + mid).mean())
        if abs(mean_prob - target_rate) < tol:
            break
        if mean_prob < target_rate:
            low = mid
        else:
            high = mid
    return mid


def binarize_logistic(
    latent_scores: np.ndarray,
    signal_strengths: list[float],
    positive_rates: list[float],
    rng: np.random.Generator,
    cascade_parent: list[int | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Convert latent scores into binary labels via bias-calibrated logistic sampling."""
    num_samples, num_tasks = latent_scores.shape
    labels = np.zeros((num_samples, num_tasks), dtype=np.int8)
    probs = np.zeros((num_samples, num_tasks), dtype=np.float64)
    biases: list[float] = []

    if cascade_parent is None:
        cascade_parent = [None] * num_tasks

    for k in range(num_tasks):
        scaled = signal_strengths[k] * latent_scores[:, k]
        parent = cascade_parent[k]
        if parent is None:
            bias_k = calibrate_logistic_bias(scaled, positive_rates[k])
            p_k = expit(scaled + bias_k)
            y_k = (rng.random(num_samples) < p_k).astype(np.int8)
        else:
            parent_mask = labels[:, parent] == 1
            parent_rate = float(parent_mask.mean())
            if parent_rate <= 0.0:
                raise RuntimeError(
                    f"Parent task {parent} produced zero positives; cannot generate cascade task {k}."
                )
            cond_rate = min(max(positive_rates[k] / parent_rate, 1e-6), 1.0 - 1e-6)
            bias_k = calibrate_logistic_bias(scaled[parent_mask], cond_rate)
            p_k = np.zeros(num_samples, dtype=np.float64)
            p_k[parent_mask] = expit(scaled[parent_mask] + bias_k)
            y_k = np.zeros(num_samples, dtype=np.int8)
            y_k[parent_mask] = (rng.random(int(parent_mask.sum())) < p_k[parent_mask]).astype(
                np.int8
            )

        labels[:, k] = y_k
        probs[:, k] = p_k
        biases.append(float(bias_k))

    return labels, probs, biases


def binarize_probit(
    latent_scores: np.ndarray,
    noise_std: float,
    positive_rates: list[float],
    rng: np.random.Generator,
    cascade_parent: list[int | None] | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Convert latent scores into binary labels via noisy quantile thresholding."""
    num_samples, num_tasks = latent_scores.shape
    labels = np.zeros((num_samples, num_tasks), dtype=np.int8)
    thresholds: list[float] = []

    if cascade_parent is None:
        cascade_parent = [None] * num_tasks

    for k in range(num_tasks):
        noise = rng.normal(0.0, noise_std, size=num_samples) if noise_std > 0.0 else 0.0
        noisy = latent_scores[:, k] + noise
        parent = cascade_parent[k]
        if parent is None:
            tau_k = float(np.quantile(noisy, 1.0 - positive_rates[k]))
            y_k = (noisy > tau_k).astype(np.int8)
        else:
            parent_mask = labels[:, parent] == 1
            parent_rate = float(parent_mask.mean())
            if parent_rate <= 0.0:
                raise RuntimeError(
                    f"Parent task {parent} produced zero positives; cannot generate cascade task {k}."
                )
            cond_rate = min(max(positive_rates[k] / parent_rate, 1e-6), 1.0 - 1e-6)
            tau_k = float(np.quantile(noisy[parent_mask], 1.0 - cond_rate))
            y_k = np.zeros(num_samples, dtype=np.int8)
            y_k[parent_mask] = (noisy[parent_mask] > tau_k).astype(np.int8)

        labels[:, k] = y_k
        thresholds.append(tau_k)

    return labels, thresholds


def _build_optional_dense_features(
    latents: np.ndarray,
    ids: np.ndarray,
    out_dim: int,
    noise_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Project flattened entity latent vectors into mixed dense features via random orthogonal map."""
    num_entities = latents.shape[0]
    flat = latents.reshape(num_entities, -1)  # (E, T*d)
    in_dim = flat.shape[1]
    proj_raw = rng.normal(0.0, 1.0, size=(in_dim, out_dim))
    q, _ = np.linalg.qr(proj_raw)
    if q.shape[1] < out_dim:
        # Pad if in_dim < out_dim
        extra = rng.normal(0.0, 1.0 / np.sqrt(in_dim), size=(in_dim, out_dim - q.shape[1]))
        proj = np.concatenate([q, extra], axis=1)
    else:
        proj = q[:, :out_dim]
    entity_dense = flat @ proj
    if noise_std > 0.0:
        entity_dense = entity_dense + rng.normal(0.0, noise_std, size=entity_dense.shape)
    return entity_dense[ids].astype(np.float32)


def split_indices(
    num_samples: int,
    train_ratio: float,
    val_ratio: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Randomly partition sample indices into train/val/test."""
    perm = rng.permutation(num_samples)
    n_train = int(round(num_samples * train_ratio))
    n_val = int(round(num_samples * val_ratio))
    return {
        "train": perm[:n_train],
        "val": perm[n_train : n_train + n_val],
        "test": perm[n_train + n_val :],
    }


def _compute_comparable_stats(
    user_ids: np.ndarray,
    labels: np.ndarray,
    num_users: int,
) -> dict[str, Any]:
    """Compute STEM-style comparable user subset stats for 2-task datasets."""
    if labels.shape[1] != 2:
        return {}
    pos0 = np.bincount(user_ids, weights=labels[:, 0], minlength=num_users)
    pos1 = np.bincount(user_ids, weights=labels[:, 1], minlength=num_users)
    total = pos0 + pos1
    active = total > 0
    if not np.any(active):
        return {"active_users": 0, "comparable_user_ratio": 0.0}
    ratio = np.divide(pos0, total, out=np.zeros_like(pos0, dtype=np.float64), where=active)
    # Users with balanced positive feedback across both tasks (e.g. 0.3 <= ratio <= 0.7)
    comparable = active & (ratio >= 0.3) & (ratio <= 0.7) & (pos0 >= 1) & (pos1 >= 1)
    return {
        "active_users": int(active.sum()),
        "comparable_users": int(comparable.sum()),
        "comparable_user_ratio": float(comparable.sum() / active.sum()),
    }


def generate_dataset(config: DatasetConfig) -> GeneratedDataset:
    """Generate a complete synthetic multi-task Two-Tower dataset."""
    config.validate()
    rng = np.random.default_rng(config.seed)

    # Step 1: Hidden latent vectors and item topics
    item_topics = rng.integers(0, config.num_topics, size=config.num_items, dtype=np.int64)
    user_latents = rng.normal(
        0.0, 1.0, size=(config.num_users, config.num_tasks, config.latent_dim)
    )
    item_latents = rng.normal(
        0.0, 1.0, size=(config.num_items, config.num_tasks, config.latent_dim)
    )

    user_ids, item_ids = sample_unique_pairs(
        config.num_users, config.num_items, config.num_samples, rng
    )
    topic_ids = item_topics[item_ids]

    # Step 2: Standardized independent nonlinear base scores
    base_scores = compute_nonlinear_base_scores(
        user_latents=user_latents,
        item_latents=item_latents,
        user_ids=user_ids,
        item_ids=item_ids,
        topic_ids=topic_ids,
        num_topics=config.num_topics,
        num_sin_terms=config.num_sin_terms,
        sin_amplitude=config.sin_amplitude,
        rng=rng,
    )

    # Step 3: Impose target task correlation matrix via Cholesky decomposition
    cholesky_l = validate_and_cholesky(np.asarray(config.correlation_matrix, dtype=np.float64))
    latent_scores = apply_correlation(base_scores, cholesky_l)

    # Optional entity-level per-task biases (for STEM comparable vs dominant ID subsets)
    if config.entity_bias_std > 0.0:
        u_bias = rng.normal(0.0, config.entity_bias_std, size=(config.num_users, config.num_tasks))
        i_bias = rng.normal(0.0, config.entity_bias_std, size=(config.num_items, config.num_tasks))
        latent_scores = latent_scores + u_bias[user_ids] + i_bias[item_ids]
        # Re-standardize each column so signal_strengths remain on a consistent scale
        latent_scores = (latent_scores - latent_scores.mean(axis=0)) / latent_scores.std(axis=0)

    # Step 4: Binarize with target positive rates
    assert config.signal_strengths is not None
    if config.binarization == "logistic":
        labels, probs, calibration_params = binarize_logistic(
            latent_scores=latent_scores,
            signal_strengths=config.signal_strengths,
            positive_rates=config.positive_rates,
            rng=rng,
            cascade_parent=config.cascade_parent,
        )
        calibration_key = "logistic_biases"
    else:
        labels, calibration_params = binarize_probit(
            latent_scores=latent_scores,
            noise_std=config.probit_noise_std,
            positive_rates=config.positive_rates,
            rng=rng,
            cascade_parent=config.cascade_parent,
        )
        probs = None
        calibration_key = "probit_thresholds"

    # Optional dense side features
    u_dense = None
    i_dense = None
    if config.dense_feature_dim > 0:
        u_dense = _build_optional_dense_features(
            user_latents, user_ids, config.dense_feature_dim, config.dense_noise_std, rng
        )
        i_dense = _build_optional_dense_features(
            item_latents, item_ids, config.dense_feature_dim, config.dense_noise_std, rng
        )

    # Split into train / val / test
    idx_map = split_indices(config.num_samples, config.train_ratio, config.val_ratio, rng)
    splits: dict[str, dict[str, np.ndarray]] = {}
    for split_name, indices in idx_map.items():
        split_dict: dict[str, np.ndarray] = {
            "user_id": user_ids[indices],
            "item_id": item_ids[indices],
            "topic_id": topic_ids[indices],
            "labels": labels[indices],
        }
        if u_dense is not None and i_dense is not None:
            split_dict["u_dense"] = u_dense[indices]
            split_dict["i_dense"] = i_dense[indices]
        splits[split_name] = split_dict

    # Summary statistics for metadata
    latent_corr_emp = np.corrcoef(latent_scores, rowvar=False)
    if config.num_tasks == 1:
        latent_corr_emp = np.array([[1.0]])
    label_corr_emp = np.corrcoef(labels.astype(np.float64), rowvar=False)
    if config.num_tasks == 1:
        label_corr_emp = np.array([[1.0]])

    train_users = set(splits["train"]["user_id"].tolist())
    train_items = set(splits["train"]["item_id"].tolist())
    test_users = splits["test"]["user_id"]
    test_items = splits["test"]["item_id"]
    warm_user_rate = (
        float(np.mean([u in train_users for u in test_users])) if test_users.size > 0 else 1.0
    )
    warm_item_rate = (
        float(np.mean([i in train_items for i in test_items])) if test_items.size > 0 else 1.0
    )

    metadata: dict[str, Any] = {
        "config": config.to_dict(),
        calibration_key: calibration_params,
        "split_sizes": {k: int(v["user_id"].shape[0]) for k, v in splits.items()},
        "empirical_positive_rates": {
            "overall": [float(x) for x in labels.mean(axis=0)],
            **{
                k: [float(x) for x in v["labels"].mean(axis=0)]
                if v["labels"].shape[0] > 0
                else []
                for k, v in splits.items()
            },
        },
        "empirical_latent_correlation": np.round(latent_corr_emp, 6).tolist(),
        "empirical_label_correlation": np.round(label_corr_emp, 6).tolist(),
        "warm_start_coverage_test": {
            "user": round(warm_user_rate, 6),
            "item": round(warm_item_rate, 6),
        },
        "comparable_stats": _compute_comparable_stats(user_ids, labels, config.num_users),
    }
    if probs is not None:
        metadata["mean_predicted_probs"] = [float(x) for x in probs.mean(axis=0)]

    return GeneratedDataset(config=config, splits=splits, metadata=metadata)


def save_dataset(dataset: GeneratedDataset, output_dir: str | Path) -> Path:
    """Save train/val/test .npz files and metadata.json into output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for split_name, arrays in dataset.splits.items():
        np.savez_compressed(out_path / f"{split_name}.npz", **arrays)

    with (out_path / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(dataset.metadata, f, indent=2, ensure_ascii=False)

    return out_path


def load_dataset(dataset_dir: str | Path) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Load saved splits and metadata.json from dataset_dir."""
    dir_path = Path(dataset_dir)
    with (dir_path / "metadata.json").open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    splits: dict[str, dict[str, np.ndarray]] = {}
    for split_name in ("train", "val", "test"):
        npz_path = dir_path / f"{split_name}.npz"
        if npz_path.exists():
            with np.load(npz_path) as data:
                splits[split_name] = {k: data[k] for k in data.files}
    return splits, metadata

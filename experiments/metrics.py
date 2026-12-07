from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def compute_task_metrics(labels: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Compute per-task AUC, LogLoss, and macro averages."""
    num_tasks = labels.shape[1]
    task_aucs: list[float] = []
    task_losses: list[float] = []

    probs_clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
    for t in range(num_tasks):
        y_t = labels[:, t]
        p_t = probs_clipped[:, t]
        if len(np.unique(y_t)) < 2:
            auc = float("nan")
        else:
            auc = float(roc_auc_score(y_t, p_t))
        bce = float(log_loss(y_t, p_t, labels=[0, 1]))
        task_aucs.append(auc)
        task_losses.append(bce)

    valid_aucs = [a for a in task_aucs if not np.isnan(a)]
    mean_auc = float(np.mean(valid_aucs)) if valid_aucs else float("nan")
    mean_loss = float(np.mean(task_losses))
    return {
        "mean_auc": mean_auc,
        "mean_bce": mean_loss,
        "task_auc": task_aucs,
        "task_bce": task_losses,
    }


def _normalized_entropy(probs: np.ndarray, axis: int = -1) -> np.ndarray:
    eps = 1e-12
    p = np.clip(probs, eps, 1.0)
    num_classes = probs.shape[axis]
    if num_classes <= 1:
        return np.zeros(probs.shape[:-1], dtype=np.float64)
    ent = -np.sum(p * np.log(p), axis=axis)
    return ent / np.log(num_classes)


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Normalized Jensen-Shannon divergence in [0, 1] (base-2 log)."""
    eps = 1e-12
    p = np.clip(p, eps, 1.0)
    p = p / p.sum()
    q = np.clip(q, eps, 1.0)
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log2(p / m)))
    kl_qm = float(np.sum(q * np.log2(q / m)))
    return 0.5 * (kl_pm + kl_qm)


def compute_gate_metrics(
    gate_weights: np.ndarray,
    topic_ids: np.ndarray | None = None,
    num_topics: int | None = None,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Compute expert differentiation and collapse metrics from gate weights (N, T, E).

    Returns:
        (metrics_dict, topic_gate_weights_or_none)
    """
    _, num_tasks, num_experts = gate_weights.shape
    mean_gate = gate_weights.mean(axis=0)  # (T, E)

    # 1. Entropy of task-averaged gate distribution (detects global expert collapse)
    mean_gate_entropy = _normalized_entropy(mean_gate, axis=-1)  # (T,)
    # 2. Mean per-sample gate entropy (distinguishes crisp input-dependent routing vs uniform)
    sample_gate_entropy = _normalized_entropy(gate_weights, axis=-1).mean(axis=0)  # (T,)

    # 3. Pairwise task differentiation (JSD and L1 total variation distance)
    jsds: list[float] = []
    l1s: list[float] = []
    for t1 in range(num_tasks):
        for t2 in range(t1 + 1, num_tasks):
            jsds.append(_js_divergence(mean_gate[t1], mean_gate[t2]))
            l1s.append(float(0.5 * np.abs(mean_gate[t1] - mean_gate[t2]).sum()))

    task_gate_jsd = float(np.mean(jsds)) if jsds else 0.0
    task_gate_l1 = float(np.mean(l1s)) if l1s else 0.0

    # 4. Topic-conditional gate weights (K, T, E)
    topic_gate: np.ndarray | None = None
    topic_gate_std = 0.0
    if topic_ids is not None and num_topics is not None:
        topic_gate = np.zeros((num_topics, num_tasks, num_experts), dtype=np.float64)
        valid_topics = []
        for k in range(num_topics):
            mask = topic_ids == k
            if np.any(mask):
                topic_gate[k] = gate_weights[mask].mean(axis=0)
                valid_topics.append(topic_gate[k])
        if len(valid_topics) > 1:
            topic_gate_std = float(np.std(np.stack(valid_topics, axis=0), axis=0).mean())

    metrics = {
        "mean_gate_weights": np.round(mean_gate, 6).tolist(),
        "mean_gate_entropy": [round(float(x), 6) for x in mean_gate_entropy],
        "sample_gate_entropy": [round(float(x), 6) for x in sample_gate_entropy],
        "task_gate_jsd": round(task_gate_jsd, 6),
        "task_gate_l1": round(task_gate_l1, 6),
        "topic_gate_std": round(topic_gate_std, 6),
    }
    return metrics, topic_gate


def compute_comparable_subset_auc(
    train_user_ids: np.ndarray,
    train_labels: np.ndarray,
    test_user_ids: np.ndarray,
    test_labels: np.ndarray,
    test_probs: np.ndarray,
    num_users: int,
) -> dict[str, Any]:
    """STEM-style evaluation split by Comparable vs Dominant users (2-task datasets)."""
    if train_labels.shape[1] != 2:
        return {}

    pos0 = np.bincount(train_user_ids, weights=train_labels[:, 0], minlength=num_users)
    pos1 = np.bincount(train_user_ids, weights=train_labels[:, 1], minlength=num_users)
    total = pos0 + pos1
    active = total > 0
    ratio = np.divide(pos0, total, out=np.zeros_like(pos0, dtype=np.float64), where=active)

    comparable_users = active & (ratio >= 0.3) & (ratio <= 0.7) & (pos0 >= 1) & (pos1 >= 1)
    dominant_users = active & (~comparable_users)

    out: dict[str, Any] = {}
    for subset_name, user_mask in (
        ("comparable", comparable_users),
        ("dominant", dominant_users),
    ):
        sample_mask = user_mask[test_user_ids]
        count = int(sample_mask.sum())
        if count == 0:
            out[subset_name] = {"num_samples": 0, "mean_auc": float("nan"), "task_auc": []}
            continue
        m = compute_task_metrics(test_labels[sample_mask], test_probs[sample_mask])
        out[subset_name] = {
            "num_samples": count,
            "mean_auc": m["mean_auc"],
            "task_auc": m["task_auc"],
        }
    return out

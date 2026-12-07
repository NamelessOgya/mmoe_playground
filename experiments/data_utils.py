from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dataset_generation import load_dataset


class TwoTowerTensorDataset(Dataset):
    """In-memory PyTorch Dataset for Two-Tower multi-task experiments."""

    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.user_id = torch.from_numpy(arrays["user_id"].astype(np.int64))
        self.item_id = torch.from_numpy(arrays["item_id"].astype(np.int64))
        self.topic_id = torch.from_numpy(arrays["topic_id"].astype(np.int64))
        self.labels = torch.from_numpy(arrays["labels"].astype(np.float32))

    def __len__(self) -> int:
        return int(self.user_id.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "user_id": self.user_id[idx],
            "item_id": self.item_id[idx],
            "topic_id": self.topic_id[idx],
            "labels": self.labels[idx],
        }


def create_dataloaders(
    dataset_dir: str | Path,
    batch_size: int = 1024,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[dict[str, DataLoader], dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Load saved dataset splits and build PyTorch DataLoaders."""
    splits, metadata = load_dataset(dataset_dir)
    loaders: dict[str, DataLoader] = {}
    for split_name in ("train", "val", "test"):
        ds = TwoTowerTensorDataset(splits[split_name])
        generator = torch.Generator()
        generator.manual_seed(seed)
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            drop_last=(split_name == "train" and len(ds) >= batch_size),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=generator if split_name == "train" else None,
        )
    return loaders, splits, metadata

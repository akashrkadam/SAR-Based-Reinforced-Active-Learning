
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.preprocessing.dataset import FUSARShipDataset, CLASS_TO_IDX


MANIFEST = Path("manifests/FUSAR_Ship_deduplicated_manifest.csv")
IMAGE_ROOT = Path("data/raw/FusarShip")

BATCH_SIZE = 4
NUM_WORKERS = 0  # Safe starting point on Windows


def calculate_seed_class_weights(manifest_path):
    df = pd.read_csv(manifest_path)

    seed = df[df["split"].str.lower() == "seed"]

    counts = (
        seed["class_label"]
        .value_counts()
        .reindex(CLASS_TO_IDX.keys(), fill_value=0)
    )

    if (counts == 0).any():
        raise ValueError(f"A class is missing from Seed: {counts.to_dict()}")

    total = counts.sum()
    num_classes = len(CLASS_TO_IDX)

    # Balanced class weights: N / (C * class_count)
    weights = total / (num_classes * counts)

    weights = torch.tensor(
        [weights[name] for name in CLASS_TO_IDX],
        dtype=torch.float32
    )

    print("Seed class counts:")
    print(counts)
    print("\nSeed class weights:")
    print(weights)

    return weights


def create_dataloaders():
    datasets = {
        "seed": FUSARShipDataset(
            MANIFEST, IMAGE_ROOT, "Seed", augment=True
        ),
        "agent": FUSARShipDataset(
            MANIFEST, IMAGE_ROOT, "Agent", augment=False
        ),
        "support": FUSARShipDataset(
            MANIFEST, IMAGE_ROOT, "Support", augment=False
        ),
        "validation": FUSARShipDataset(
            MANIFEST, IMAGE_ROOT, "Validation", augment=False
        ),
        "test": FUSARShipDataset(
            MANIFEST, IMAGE_ROOT, "Test", augment=False
        ),
    }

    loaders = {
        name: DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=(name == "seed"),
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available()
        )
        for name, dataset in datasets.items()
    }

    class_weights = calculate_seed_class_weights(MANIFEST)

    return loaders, class_weights


if __name__ == "__main__":
    loaders, class_weights = create_dataloaders()

    print("\nDataLoader verification:")

    for name, loader in loaders.items():
        batch = next(iter(loader))

        print(
            f"{name:12s} | "
            f"images: {tuple(batch['image'].shape)} | "
            f"labels: {tuple(batch['label'].shape)} | "
            f"range: "
            f"{batch['image'].min().item():.3f} - "
            f"{batch['image'].max().item():.3f}"
        )

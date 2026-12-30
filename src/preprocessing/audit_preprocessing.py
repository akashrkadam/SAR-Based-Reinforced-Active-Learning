
from collections import Counter

import numpy as np
import pandas as pd
import torch

from src.preprocessing.dataset import (
    FUSARShipDataset,
    CLASS_TO_IDX
)


MANIFEST = "manifests/FUSAR_Ship_deduplicated_manifest.csv"
IMAGE_ROOT = "data/raw/FusarShip"

EXPECTED_SPLIT_COUNTS = {
    "seed": 207,
    "agent": 412,
    "support": 1414,
    "validation": 428,
    "test": 431,
}

EXPECTED_CLASS_COUNTS = {
    "Cargo": 1882,
    "Fishing": 771,
    "Tanker": 239,
}

EXPECTED_NONSTANDARD_IDS = {
    "Ship_C04S02N0307": (512, 448),
    "Ship_C04S03N0003": (512, 448),
    "Ship_C01S07N1608": (488, 512),
}


def audit_split(split):

    dataset = FUSARShipDataset(
        manifest_path=MANIFEST,
        image_root=IMAGE_ROOT,
        split=split,
        augment=False
    )

    class_counts = Counter()
    dimensions = Counter()
    failures = []
    seen_ids = set()

    for index in range(len(dataset)):

        try:
            sample = dataset[index]

            image = sample["image"]
            label = sample["label"]
            image_id = sample["image_id"]
            padding = sample["padding"]

            # Tensor shape
            assert image.shape == (1, 512, 512), (
                f"Unexpected shape: {image.shape}"
            )

            # Tensor dtype
            assert image.dtype == torch.float32

            # Finite values
            assert torch.isfinite(image).all()

            # Pixel range
            assert image.min().item() >= 0.0
            assert image.max().item() <= 1.0

            # Label validity
            assert label.item() in CLASS_TO_IDX.values()

            # Duplicate ID check
            assert image_id not in seen_ids
            seen_ids.add(image_id)

            class_name = next(
                name for name, value in CLASS_TO_IDX.items()
                if value == label.item()
            )

            class_counts[class_name] += 1

            original_size = (
                padding["original_height"],
                padding["original_width"]
            )

            dimensions[original_size] += 1

        except Exception as error:

            failures.append({
                "index": index,
                "error": str(error)
            })

    return {
        "total": len(dataset),
        "class_counts": class_counts,
        "dimensions": dimensions,
        "failures": failures,
        "unique_ids": len(seen_ids),
    }


def main():

    manifest = pd.read_csv(MANIFEST)

    print("=" * 60)
    print("COMPLETE PREPROCESSING AUDIT")
    print("=" * 60)

    # 1. Manifest-level checks
    print("\n1. MANIFEST CHECKS")

    total_manifest = len(manifest)

    print("Total manifest records:", total_manifest)

    print("\nClass distribution:")
    print(manifest["class_label"].value_counts())

    print("\nSplit distribution:")
    print(
        manifest["split"].str.lower().value_counts()
    )

    # 2. Check expected class counts
    print("\n2. CLASS COUNT CHECK")

    actual_classes = manifest["class_label"].value_counts().to_dict()

    for class_name, expected in EXPECTED_CLASS_COUNTS.items():

        actual = actual_classes.get(class_name, 0)

        status = "PASS" if actual == expected else "FAIL"

        print(
            f"{class_name:10s} | "
            f"Expected: {expected:4d} | "
            f"Actual: {actual:4d} | {status}"
        )

    # 3. Check split counts
    print("\n3. SPLIT COUNT CHECK")

    actual_splits = (
        manifest["split"].str.lower().value_counts().to_dict()
    )

    for split, expected in EXPECTED_SPLIT_COUNTS.items():

        actual = actual_splits.get(split, 0)

        status = "PASS" if actual == expected else "FAIL"

        print(
            f"{split:12s} | "
            f"Expected: {expected:4d} | "
            f"Actual: {actual:4d} | {status}"
        )

    # 4. Check augmentation configuration
    print("\n4. AUGMENTATION CONFIGURATION")

    for split in EXPECTED_SPLIT_COUNTS:

        dataset = FUSARShipDataset(
            MANIFEST,
            IMAGE_ROOT,
            split,
            augment=(split == "seed")
        )

        enabled = dataset.augment is not None

        expected_enabled = split == "seed"

        status = "PASS" if enabled == expected_enabled else "FAIL"

        print(
            f"{split:12s} | "
            f"Augmentation: {enabled} | {status}"
        )

    # 5. Audit every image
    print("\n5. FULL IMAGE AUDIT")

    total_checked = 0
    all_failures = []

    for split in EXPECTED_SPLIT_COUNTS:

        print(f"\nAuditing {split.upper()}...")

        result = audit_split(split)

        total_checked += result["total"]

        print("Images:", result["total"])
        print("Unique IDs:", result["unique_ids"])
        print("Class counts:", dict(result["class_counts"]))
        print("Original dimensions:", dict(result["dimensions"]))
        print("Failures:", len(result["failures"]))

        for failure in result["failures"]:
            all_failures.append({
                "split": split,
                **failure
            })

    # 6. Check non-standard images
    print("\n6. NON-STANDARD IMAGE CHECK")

    for image_id, expected_size in EXPECTED_NONSTANDARD_IDS.items():

        row = manifest[manifest["id"] == image_id]

        if row.empty:
            print(f"{image_id}: NOT FOUND IN MANIFEST")
            continue

        split = row.iloc[0]["split"]

        dataset = FUSARShipDataset(
            MANIFEST,
            IMAGE_ROOT,
            split,
            augment=False
        )

        index = dataset.manifest.index[
            dataset.manifest["id"] == image_id
        ][0]

        sample = dataset[index]

        actual_size = (
            sample["padding"]["original_height"],
            sample["padding"]["original_width"]
        )

        status = "PASS" if actual_size == expected_size else "FAIL"

        print(
            f"{image_id} | "
            f"Expected: {expected_size} | "
            f"Actual: {actual_size} | {status}"
        )

    # 7. Final summary
    print("\n" + "=" * 60)
    print("FINAL AUDIT SUMMARY")
    print("=" * 60)

    print("Total images inspected:", total_checked)
    print("Total failures:", len(all_failures))

    if total_checked != total_manifest:
        print("WARNING: Manifest and inspected image counts differ.")

    if all_failures:
        print("\nFAILED RECORDS:")

        for failure in all_failures[:20]:
            print(failure)

    else:
        print("\nAll images loaded and passed tensor validation.")

    print("=" * 60)


if __name__ == "__main__":
    main()

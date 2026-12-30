
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path("outputs/ral/features/resnet18")

FILES = {
    "Seed": {
        "metadata": BASE / "seed_metadata.csv",
        "features": BASE / "seed_features.npz",
    },
    "Agent": {
        "metadata": BASE / "agent_metadata.csv",
        "features": BASE / "agent_features.npz",
    },
}


def inspect_pool(name, paths):
    print(f"\n{'=' * 60}")
    print(f"{name.upper()} FEATURE ARTIFACTS")
    print("=" * 60)

    metadata = pd.read_csv(paths["metadata"])
    print("\nMetadata shape:", metadata.shape)
    print("Metadata columns:", metadata.columns.tolist())
    print("\nFirst 3 metadata rows:")
    print(metadata.head(3).to_string(index=False))

    archive = np.load(paths["features"])

    print("\nNPZ arrays:")
    for key in archive.files:
        array = archive[key]
        print(
            f"  {key}: shape={array.shape}, "
            f"dtype={array.dtype}"
        )

    archive.close()


def main():
    for name, paths in FILES.items():
        inspect_pool(name, paths)


if __name__ == "__main__":
    main()

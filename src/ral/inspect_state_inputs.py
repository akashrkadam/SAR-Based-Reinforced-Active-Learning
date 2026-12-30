
from pathlib import Path
import pandas as pd

files = {
    "ResNet Agent metadata": Path(
        "outputs/ral/features/resnet18/agent_metadata.csv"
    ),
    "Custom CNN Agent metadata": Path(
        "outputs/ral/features/custom_cnn/agent_metadata.csv"
    ),
    "Original diversity scores": Path(
        "outputs/ral/diversity/agent_diversity_scores.csv"
    ),
    "Vessel-aware diversity scores": Path(
        "outputs/ral/diversity/vessel_analysis/"
        "vessel_aware_diversity_scores.csv"
    ),
}

for name, path in files.items():
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    if not path.exists():
        print(f"FILE NOT FOUND: {path}")
        continue

    df = pd.read_csv(path)

    print("Shape:", df.shape)
    print("Columns:")
    for column in df.columns:
        print("  ", column)

    print("\nFirst two rows:")
    print(df.head(2).to_string(index=False))

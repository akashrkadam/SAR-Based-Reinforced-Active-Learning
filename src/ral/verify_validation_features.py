
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path("outputs/ral/features/resnet18")

metadata = pd.read_csv(
    BASE / "validation_metadata.csv"
)

archive = np.load(
    BASE / "validation_features.npz"
)

embeddings = archive["embeddings"]
logits = archive["logits"]
probabilities = archive["probabilities"]
predictions = archive["predictions"]
entropy = archive["entropy"]

print("=" * 60)
print("VALIDATION FEATURE VERIFICATION")
print("=" * 60)

print("Metadata:", metadata.shape)
print("Embeddings:", embeddings.shape)
print("Logits:", logits.shape)
print("Probabilities:", probabilities.shape)
print("Predictions:", predictions.shape)
print("Entropy:", entropy.shape)

assert len(metadata) == 428
assert embeddings.shape == (428, 512)
assert logits.shape == (428, 3)
assert probabilities.shape == (428, 3)
assert predictions.shape == (428,)
assert entropy.shape == (428,)

assert metadata["image_id"].is_unique
assert np.isfinite(embeddings).all()
assert np.isfinite(probabilities).all()
assert np.isfinite(entropy).all()

assert np.allclose(
    probabilities.sum(axis=1),
    1.0,
    atol=1e-5
)

assert "class_label" not in metadata.columns

print("\n[PASS] All validation feature checks passed.")

archive.close()

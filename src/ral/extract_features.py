
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.preprocessing.dataset import (
    FUSARShipDataset,
    CLASS_TO_IDX,
)
from src.preprocessing.prepare_data import (
    MANIFEST,
    IMAGE_ROOT,
    BATCH_SIZE,
)

from src.models.custom_cnn import CustomCNN
from src.models.resnet18 import ResNet18SAR



# CONFIGURATION


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if DEVICE.type == "cpu":
    torch.set_num_threads(4)

OUTPUT_ROOT = Path("outputs/ral/features")

CHECKPOINTS = {
    "resnet18": Path(
        "outputs/resnet18/checkpoints/best_model.pth"
    ),
}

# Extract only the missing split.
# Existing Seed and Agent artifacts remain unchanged.
SPLITS = ["Validation"]
CLASS_NAMES = [
    name
    for name, index in sorted(
        CLASS_TO_IDX.items(),
        key=lambda item: item[1]
    )
]

NUM_CLASSES = len(CLASS_NAMES)

print("=" * 65)
print("SAR RAL FEATURE EXTRACTION")
print("=" * 65)

print(f"Device: {DEVICE}")
print(f"Classes: {CLASS_NAMES}")



# CREATE NON-AUGMENTED EXTRACTION LOADERS


def create_extraction_loaders():

    loaders = {}

    for split in SPLITS:

        dataset = FUSARShipDataset(
            manifest_path=MANIFEST,
            image_root=IMAGE_ROOT,
            split=split,
            augment=False
        )

        loaders[split.lower()] = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available()
        )

    return loaders


loaders = create_extraction_loaders()

print("\nDataset sizes:")

for split, loader in loaders.items():

    print(
        f"{split.capitalize():10s}: "
        f"{len(loader.dataset)}"
    )



# MODEL INITIALIZATION


def load_model(model_name, checkpoint_path):

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    if model_name == "custom_cnn":

        model = CustomCNN(
            num_classes=NUM_CLASSES,
            dropout=0.4
        )

    elif model_name == "resnet18":

        # Avoid downloading pretrained weights again.
        # The checkpoint contains the trained parameters.
        model = ResNet18SAR(
            num_classes=NUM_CLASSES,
            dropout=0.4,
            pretrained=False
        )

    else:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    print(f"\nLoaded {model_name}")
    print(f"Checkpoint: {checkpoint_path}")

    if "epoch" in checkpoint:
        print(f"Best epoch: {checkpoint['epoch']}")

    if "val_macro_f1" in checkpoint:
        print(
            "Validation Macro-F1: "
            f"{checkpoint['val_macro_f1']:.4f}"
        )

    return model



# FEATURE EXTRACTION


@torch.inference_mode()
def extract_split_features(model, loader, split):

    all_embeddings = []
    all_logits = []
    all_probabilities = []

    all_predictions = []
    all_entropies = []

    metadata = []

    for batch in loader:

        images = batch["image"].to(DEVICE)

        # We deliberately do not access batch["label"].
        logits, embeddings = model(
            images,
            return_features=True
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        # Predictive entropy:
        # Higher entropy means greater uncertainty.
        entropy = -torch.sum(
            probabilities
            * torch.log(
                probabilities.clamp(min=1e-8)
            ),
            dim=1
        )

        all_embeddings.append(
            embeddings.cpu().numpy()
        )

        all_logits.append(
            logits.cpu().numpy()
        )

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy().tolist()
        )

        all_entropies.extend(
            entropy.cpu().numpy().tolist()
        )

        batch_size = len(batch["image_id"])

        for i in range(batch_size):

            metadata.append({
                "image_id": batch["image_id"][i],
                "mmsi": batch["mmsi"][i],
                "split": split
            })

    embeddings = np.concatenate(
        all_embeddings,
        axis=0
    )

    logits = np.concatenate(
        all_logits,
        axis=0
    )

    probabilities = np.concatenate(
        all_probabilities,
        axis=0
    )

    predictions = np.asarray(
        all_predictions,
        dtype=np.int64
    )

    entropies = np.asarray(
        all_entropies,
        dtype=np.float32
    )

    metadata_df = pd.DataFrame(metadata)

    if len(metadata_df) != len(embeddings):
        raise RuntimeError(
            "Metadata and embedding counts do not match."
        )

    return {
        "metadata": metadata_df,
        "embeddings": embeddings,
        "logits": logits,
        "probabilities": probabilities,
        "predictions": predictions,
        "entropy": entropies
    }



# SAVE EXTRACTION RESULTS


def save_features(model_name, split, results):

    output_dir = OUTPUT_ROOT / model_name

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata_path = (
        output_dir / f"{split.lower()}_metadata.csv"
    )

    features_path = (
        output_dir / f"{split.lower()}_features.npz"
    )

    metadata_df = results["metadata"].copy()

    metadata_df["predicted_class"] = [
        CLASS_NAMES[index]
        for index in results["predictions"]
    ]

    metadata_df["prediction_entropy"] = (
        results["entropy"]
    )

    for index, class_name in enumerate(CLASS_NAMES):

        metadata_df[
            f"prob_{class_name}"
        ] = results["probabilities"][:, index]

    metadata_df.to_csv(
        metadata_path,
        index=False
    )

    np.savez_compressed(
        features_path,
        embeddings=results["embeddings"],
        logits=results["logits"],
        probabilities=results["probabilities"],
        predictions=results["predictions"],
        entropy=results["entropy"]
    )

    print(f"\nSaved {model_name} - {split}")
    print(f"Metadata: {metadata_path}")
    print(f"Features: {features_path}")

    print(
        "Embedding shape:",
        results["embeddings"].shape
    )



# MAIN EXECUTION


def main():

    for model_name, checkpoint_path in CHECKPOINTS.items():

        print("\n" + "=" * 65)
        print(f"MODEL: {model_name.upper()}")
        print("=" * 65)

        model = load_model(
            model_name,
            checkpoint_path
        )

        for split, loader in loaders.items():

            print(f"\nExtracting {split} features...")

            results = extract_split_features(
                model,
                loader,
                split
            )

            save_features(
                model_name,
                split,
                results
            )

            print(
                f"Images processed: "
                f"{len(results['metadata'])}"
            )

            print(
                "Mean prediction entropy: "
                f"{results['entropy'].mean():.4f}"
            )

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + "=" * 65)
    print("FEATURE EXTRACTION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()

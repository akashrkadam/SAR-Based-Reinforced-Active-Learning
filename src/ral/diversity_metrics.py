
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pytorch_msssim import ms_ssim

from src.preprocessing.dataset import FUSARShipDataset
from src.preprocessing.prepare_data import MANIFEST, IMAGE_ROOT



# CONFIGURATION


DEVICE = torch.device("cpu")

PROJECT_ROOT = Path.cwd()

FEATURE_ROOT = PROJECT_ROOT / "outputs" / "ral" / "features"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "ral" / "diversity"

MODELS = ["custom_cnn", "resnet18"]

SPLITS = ["Seed", "Agent"]

HISTOGRAM_BINS = 64

# Average distance to the k nearest Seed images.
K_NEIGHBORS = 5

# MS-SSIM image resolution.
# Original images are 512x512.
MSSSIM_SIZE = 256

# Number of image pairs processed together.
MSSSIM_BATCH_SIZE = 32

# Dataset loading
NUM_WORKERS = 0



# DATASET LOADING


def load_split_images(split, expected_image_ids):
    """
    Load original, unaugmented images for a split.

    Ground-truth labels are deliberately not accessed.

    Images are resized to MSSSIM_SIZE for structural
    similarity calculations.
    """

    dataset = FUSARShipDataset(
        manifest_path=MANIFEST,
        image_root=IMAGE_ROOT,
        split=split,
        augment=False
    )

    image_map = {}

    for index in range(len(dataset)):

        sample = dataset[index]

        image_id = str(sample["image_id"])

        image = sample["image"].float()

        # Resize only for MS-SSIM computation.
        image = F.interpolate(
            image.unsqueeze(0),
            size=(MSSSIM_SIZE, MSSSIM_SIZE),
            mode="area"
        ).squeeze(0)

        image_map[image_id] = image

    missing = set(expected_image_ids) - set(image_map)

    if missing:
        raise ValueError(
            f"{len(missing)} images missing from {split} dataset. "
            f"Examples: {list(missing)[:5]}"
        )

    # Preserve the exact order of extracted feature metadata.
    ordered_images = torch.stack(
        [image_map[str(image_id)] for image_id in expected_image_ids]
    )

    print(
        f"{split}: loaded {len(ordered_images)} images "
        f"for MS-SSIM"
    )

    return ordered_images



# FEATURE LOADING


def load_extracted_features(model_name, split):

    folder = FEATURE_ROOT / model_name

    metadata_path = folder / f"{split.lower()}_metadata.csv"
    features_path = folder / f"{split.lower()}_features.npz"

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    if not features_path.exists():
        raise FileNotFoundError(features_path)

    metadata = pd.read_csv(metadata_path)

    features = np.load(features_path)

    embeddings = features["embeddings"].astype(np.float32)

    if len(metadata) != len(embeddings):
        raise ValueError(
            f"{model_name}/{split}: metadata and embedding "
            f"counts do not match."
        )

    if metadata["image_id"].duplicated().any():
        raise ValueError(
            f"Duplicate image IDs found in {model_name}/{split}."
        )

    return metadata, embeddings



# HISTOGRAM EXTRACTION


def calculate_histograms(images, bins=HISTOGRAM_BINS):
    """
    Calculate normalized grayscale intensity histograms.

    Input:
        images: [N, 1, H, W], values in [0, 1]

    Output:
        histograms: [N, bins]
    """

    histograms = []

    for image in images:

        values = image.squeeze(0).numpy().ravel()

        hist, _ = np.histogram(
            values,
            bins=bins,
            range=(0.0, 1.0),
            density=False
        )

        hist = hist.astype(np.float32)

        hist /= hist.sum() + 1e-12

        histograms.append(hist)

    return np.stack(histograms)



# HISTOGRAM EARTH MOVER'S DISTANCE


def histogram_emd_matrix(agent_histograms, seed_histograms):
    """
    Calculate pairwise 1D Wasserstein distances between
    normalized histograms.

    For equally spaced histogram bins, 1D EMD is the sum
    of absolute CDF differences multiplied by bin width.

    Output:
        [N_AGENT, N_SEED]
    """

    agent_cdf = np.cumsum(agent_histograms, axis=1)

    seed_cdf = np.cumsum(seed_histograms, axis=1)

    differences = np.abs(
        agent_cdf[:, None, :] -
        seed_cdf[None, :, :]
    )

    bin_width = 1.0 / HISTOGRAM_BINS

    distances = differences.sum(axis=2) * bin_width

    return distances.astype(np.float32)



# COSINE DISTANCE


def cosine_distance_matrix(agent_embeddings, seed_embeddings):
    """
    Calculate pairwise cosine distance.

    Distance = 1 - cosine similarity.

    Output:
        [N_AGENT, N_SEED]
    """

    agent_norm = agent_embeddings / (
        np.linalg.norm(
            agent_embeddings,
            axis=1,
            keepdims=True
        ) + 1e-12
    )

    seed_norm = seed_embeddings / (
        np.linalg.norm(
            seed_embeddings,
            axis=1,
            keepdims=True
        ) + 1e-12
    )

    similarity = agent_norm @ seed_norm.T

    similarity = np.clip(similarity, -1.0, 1.0)

    distances = 1.0 - similarity

    return distances.astype(np.float32)



# MS-SSIM DISTANCE


def msssim_distance_matrix(agent_images, seed_images):
    """
    Calculate pairwise multiscale structural similarity.

    Distance = 1 - MS-SSIM.

    Images must have shape:
        [N, 1, H, W]

    Images must be in [0, 1].

    Output:
        [N_AGENT, N_SEED]
    """

    n_agent = len(agent_images)
    n_seed = len(seed_images)

    total_pairs = n_agent * n_seed

    distances = np.empty(
        (n_agent, n_seed),
        dtype=np.float32
    )

    print(f"Total MS-SSIM comparisons: {total_pairs}")

    agent_images = agent_images.to(DEVICE)
    seed_images = seed_images.to(DEVICE)

    pair_start = 0

    with torch.no_grad():

        while pair_start < total_pairs:

            pair_end = min(
                pair_start + MSSSIM_BATCH_SIZE,
                total_pairs
            )

            pair_indices = torch.arange(
                pair_start,
                pair_end,
                device=DEVICE
            )

            agent_indices = pair_indices // n_seed
            seed_indices = pair_indices % n_seed

            agent_batch = agent_images[agent_indices]
            seed_batch = seed_images[seed_indices]

            similarities = ms_ssim(
                agent_batch,
                seed_batch,
                data_range=1.0,
                size_average=False
            )

            batch_distances = (
                1.0 - similarities
            ).clamp(0.0, 1.0)

            batch_distances = batch_distances.cpu().numpy()

            for offset, distance in enumerate(batch_distances):

                flat_index = pair_start + offset

                agent_index = flat_index // n_seed
                seed_index = flat_index % n_seed

                distances[agent_index, seed_index] = distance

            pair_start = pair_end

            if pair_start % 5000 == 0 or pair_start == total_pairs:

                print(
                    f"MS-SSIM progress: "
                    f"{pair_start}/{total_pairs} "
                    f"({100 * pair_start / total_pairs:.1f}%)"
                )

    return distances



# NEAREST-K DIVERSITY SCORES


def calculate_nearest_k_scores(distance_matrix, k=K_NEIGHBORS):
    """
    For every Agent image, calculate:

    1. Minimum distance to Seed.
    2. Mean distance to k nearest Seed images.

    Higher values indicate greater diversity relative
    to the Seed Pool.
    """

    n_seed = distance_matrix.shape[1]

    if k > n_seed:
        raise ValueError(
            f"k={k} exceeds Seed Pool size={n_seed}"
        )

    sorted_distances = np.sort(
        distance_matrix,
        axis=1
    )

    nearest_distance = sorted_distances[:, 0]

    mean_k_distance = sorted_distances[:, :k].mean(axis=1)

    return nearest_distance, mean_k_distance



# PROCESS ONE MODEL


def process_model(model_name, seed_images, agent_images,
                  seed_metadata, agent_metadata):

    print("\n" + "=" * 65)
    print(f"PROCESSING MODEL: {model_name.upper()}")
    print("=" * 65)

    # Load embeddings
    seed_features_metadata, seed_embeddings = (
        load_extracted_features(model_name, "seed")
    )

    agent_features_metadata, agent_embeddings = (
        load_extracted_features(model_name, "agent")
    )

    # Verify image order against shared image datasets.
    if not np.array_equal(
        seed_metadata["image_id"].astype(str).to_numpy(),
        seed_features_metadata["image_id"].astype(str).to_numpy()
    ):
        raise ValueError(
            f"Seed image order mismatch for {model_name}."
        )

    if not np.array_equal(
        agent_metadata["image_id"].astype(str).to_numpy(),
        agent_features_metadata["image_id"].astype(str).to_numpy()
    ):
        raise ValueError(
            f"Agent image order mismatch for {model_name}."
        )

    # --------------------------------------------------------
    # COSINE DISTANCE
    # --------------------------------------------------------

    print("\nCalculating cosine distances...")

    cosine_distances = cosine_distance_matrix(
        agent_embeddings,
        seed_embeddings
    )

    # --------------------------------------------------------
    # NEAREST-K COSINE DIVERSITY
    # --------------------------------------------------------

    cosine_nearest, cosine_mean_k = calculate_nearest_k_scores(
        cosine_distances
    )

    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    output = pd.DataFrame({
        "image_id": agent_metadata["image_id"].astype(str),
        "mmsi": agent_metadata["mmsi"].astype(str),

        "cosine_nearest_seed": cosine_nearest,
        "cosine_mean_k_seed": cosine_mean_k
    })

    # Save pairwise matrix for future experiments.
    model_output = OUTPUT_ROOT / model_name

    model_output.mkdir(parents=True, exist_ok=True)

    np.save(
        model_output / "cosine_distance_matrix.npy",
        cosine_distances
    )

    return output



# MAIN PIPELINE


def main():

    print("=" * 65)
    print("SAR RAL DIVERSITY METRIC CALCULATION")
    print("=" * 65)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # LOAD METADATA
    # --------------------------------------------------------

    seed_metadata, _ = load_extracted_features(
        "custom_cnn", "seed"
    )

    agent_metadata, _ = load_extracted_features(
        "custom_cnn", "agent"
    )

    print("\nDataset sizes:")
    print(f"Seed  : {len(seed_metadata)}")
    print(f"Agent : {len(agent_metadata)}")

    # --------------------------------------------------------
    # LOAD ORIGINAL IMAGES
    # --------------------------------------------------------

    print("\nLoading original images...")

    seed_images = load_split_images(
        "Seed",
        seed_metadata["image_id"].astype(str).tolist()
    )

    agent_images = load_split_images(
        "Agent",
        agent_metadata["image_id"].astype(str).tolist()
    )

    # --------------------------------------------------------
    # HISTOGRAM EMD
    # --------------------------------------------------------

    print("\nCalculating intensity histograms...")

    seed_histograms = calculate_histograms(seed_images)
    agent_histograms = calculate_histograms(agent_images)

    print("Calculating Histogram EMD matrix...")

    histogram_distances = histogram_emd_matrix(
        agent_histograms,
        seed_histograms
    )

    hist_nearest, hist_mean_k = calculate_nearest_k_scores(
        histogram_distances
    )

    # Save pairwise histogram distance matrix.
    np.save(
        OUTPUT_ROOT / "histogram_emd_distance_matrix.npy",
        histogram_distances
    )

    # --------------------------------------------------------
    # MS-SSIM
    # --------------------------------------------------------

    print("\nCalculating MS-SSIM distances...")

    msssim_distances = msssim_distance_matrix(
        agent_images,
        seed_images
    )

    msssim_nearest, msssim_mean_k = calculate_nearest_k_scores(
        msssim_distances
    )

    np.save(
        OUTPUT_ROOT / "msssim_distance_matrix.npy",
        msssim_distances
    )

    # --------------------------------------------------------
    # PROCESS EACH MODEL'S EMBEDDINGS
    # --------------------------------------------------------

    model_results = {}

    for model_name in MODELS:

        model_results[model_name] = process_model(
            model_name,
            seed_images,
            agent_images,
            seed_metadata,
            agent_metadata
        )

    # --------------------------------------------------------
    # COMBINE METRIC RESULTS
    # --------------------------------------------------------

    final_scores = pd.DataFrame({
        "image_id": agent_metadata["image_id"].astype(str),
        "mmsi": agent_metadata["mmsi"].astype(str),

        "histogram_emd_nearest_seed": hist_nearest,
        "histogram_emd_mean_k_seed": hist_mean_k,

        "msssim_nearest_seed": msssim_nearest,
        "msssim_mean_k_seed": msssim_mean_k,

        "custom_cnn_cosine_nearest_seed":
            model_results["custom_cnn"]["cosine_nearest_seed"],

        "custom_cnn_cosine_mean_k_seed":
            model_results["custom_cnn"]["cosine_mean_k_seed"],

        "resnet18_cosine_nearest_seed":
            model_results["resnet18"]["cosine_nearest_seed"],

        "resnet18_cosine_mean_k_seed":
            model_results["resnet18"]["cosine_mean_k_seed"]
    })

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    output_csv = OUTPUT_ROOT / "agent_diversity_scores.csv"

    final_scores.to_csv(output_csv, index=False)

    # Summary statistics
    summary = {
        "seed_images": int(len(seed_metadata)),
        "agent_images": int(len(agent_metadata)),
        "histogram_bins": HISTOGRAM_BINS,
        "nearest_neighbors_k": K_NEIGHBORS,
        "msssim_resolution": MSSSIM_SIZE,
        "metrics": {}
    }

    metric_columns = [
        "histogram_emd_mean_k_seed",
        "msssim_mean_k_seed",
        "custom_cnn_cosine_mean_k_seed",
        "resnet18_cosine_mean_k_seed"
    ]

    for column in metric_columns:

        summary["metrics"][column] = {
            "mean": float(final_scores[column].mean()),
            "std": float(final_scores[column].std()),
            "min": float(final_scores[column].min()),
            "max": float(final_scores[column].max())
        }

    with open(
        OUTPUT_ROOT / "diversity_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("DIVERSITY METRICS COMPLETED")
    print("=" * 65)

    print(f"\nResults saved to: {OUTPUT_ROOT}")

    print("\nMean diversity scores:")

    for column in metric_columns:

        print(
            f"{column:40s}: "
            f"{final_scores[column].mean():.4f}"
        )

    print("\nOutput files:")
    print("1. agent_diversity_scores.csv")
    print("2. diversity_summary.json")
    print("3. histogram_emd_distance_matrix.npy")
    print("4. msssim_distance_matrix.npy")
    print("5. custom_cnn/cosine_distance_matrix.npy")
    print("6. resnet18/cosine_distance_matrix.npy")


if __name__ == "__main__":
    main()

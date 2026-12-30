
import numpy as np
import pandas as pd


def select_batch(
    candidates,
    scores,
    batch_size=16,
    image_id_column="image_id",
    mmsi_column="mmsi",
):
    """
    Select a batch using acquisition scores.

    Constraint:
        At most one image per MMSI in a single batch.

    Args:
        candidates: DataFrame containing image_id and mmsi.
        scores: One numerical score per candidate.
        batch_size: Maximum batch size.

    Returns:
        DataFrame containing selected candidates and their ranks.
    """

    required = {image_id_column, mmsi_column}
    missing = required - set(candidates.columns)

    if missing:
        raise ValueError(
            f"Candidate table missing columns: {missing}"
        )

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if len(candidates) != len(scores):
        raise ValueError(
            "Number of scores must match number of candidates."
        )

    if candidates.empty:
        raise ValueError("Candidate pool is empty.")

    if candidates[image_id_column].isna().any():
        raise ValueError("Candidate image IDs contain missing values.")

    if candidates[mmsi_column].isna().any():
        raise ValueError("Candidate MMSIs contain missing values.")

    if candidates[image_id_column].duplicated().any():
        raise ValueError("Duplicate candidate image IDs.")

    scores = np.asarray(scores, dtype=np.float64)

    if not np.isfinite(scores).all():
        raise ValueError("Acquisition scores contain NaN or Inf.")

    ranked = candidates[
        [image_id_column, mmsi_column]
    ].copy()

    ranked["_score"] = scores
    ranked[mmsi_column] = ranked[mmsi_column].astype(str)

    # Stable tie-breaking by image ID.
    ranked = ranked.sort_values(
        ["_score", image_id_column],
        ascending=[False, True],
        kind="mergesort",
    )

    selected_indices = []
    selected_vessels = set()

    for index, row in ranked.iterrows():

        mmsi = row[mmsi_column]

        if mmsi in selected_vessels:
            continue

        selected_indices.append(index)
        selected_vessels.add(mmsi)

        if len(selected_indices) >= batch_size:
            break

    selected = ranked.loc[selected_indices].copy()

    selected = selected.rename(
        columns={"_score": "acquisition_score"}
    )

    selected.insert(
        0,
        "selection_rank",
        np.arange(1, len(selected) + 1)
    )

    selected = selected.reset_index(drop=True)

    if selected[mmsi_column].duplicated().any():
        raise RuntimeError("Vessel constraint was violated.")

    return selected


def remove_selected_candidates(
    candidates,
    selected_image_ids,
    image_id_column="image_id",
):
    """Remove annotated candidates from the unlabeled pool."""

    selected_ids = set(str(x) for x in selected_image_ids)

    remaining = candidates[
        ~candidates[image_id_column].astype(str).isin(selected_ids)
    ].copy()

    if len(remaining) != len(candidates) - len(selected_ids):
        raise ValueError(
            "Some selected IDs were not present in the candidate pool."
        )

    return remaining.reset_index(drop=True)

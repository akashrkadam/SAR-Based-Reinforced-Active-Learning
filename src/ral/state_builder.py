
from pathlib import Path
import json

import numpy as np
import pandas as pd



# CONFIGURATION


BASE_DIR = Path("outputs/ral")

AGENT_METADATA = (
    BASE_DIR / "features" / "resnet18" / "agent_metadata.csv"
)

DIVERSITY_FILE = (
    BASE_DIR / "diversity" / "vessel_analysis"
    / "vessel_aware_diversity_scores.csv"
)

OUTPUT_DIR = BASE_DIR / "states"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_PROBABILITY_COLUMNS = [
    "prob_Cargo",
    "prob_Fishing",
    "prob_Tanker",
]

# Maximum history count represented by the normalized
# vessel-history feature.
MAX_VESSEL_HISTORY = 3

# Natural logarithm of number of classes.
LOG_NUM_CLASSES = np.log(3.0)

FEATURE_NAMES = [
    "prob_Cargo",
    "prob_Fishing",
    "prob_Tanker",
    "prediction_entropy",
    "resnet18_diversity",
    "msssim_diversity",
    "selected_images_from_same_vessel",
]



# LOAD INPUT FILES


def load_agent_inputs():

    if not AGENT_METADATA.exists():
        raise FileNotFoundError(AGENT_METADATA)

    if not DIVERSITY_FILE.exists():
        raise FileNotFoundError(DIVERSITY_FILE)

    agent = pd.read_csv(AGENT_METADATA)
    diversity = pd.read_csv(DIVERSITY_FILE)

    print("Agent metadata:", agent.shape)
    print("Diversity data:", diversity.shape)

    return agent, diversity



# VALIDATE INPUTS


def validate_agent_inputs(agent, diversity):

    required_agent = {
        "image_id",
        "mmsi",
        "split",
        "prediction_entropy",
        *CLASS_PROBABILITY_COLUMNS,
    }

    required_diversity = {
        "image_id",
        "mmsi",
        "resnet18_cosine_image_level",
        "msssim_image_level",
    }

    missing_agent = required_agent - set(agent.columns)
    missing_diversity = required_diversity - set(diversity.columns)

    if missing_agent:
        raise ValueError(
            f"Agent metadata missing columns: {missing_agent}"
        )

    if missing_diversity:
        raise ValueError(
            f"Diversity file missing columns: {missing_diversity}"
        )

    if agent["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs in Agent metadata.")

    if diversity["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs in diversity file.")

    if agent["image_id"].isna().any():
        raise ValueError("Missing Agent image IDs.")

    if diversity["image_id"].isna().any():
        raise ValueError("Missing diversity image IDs.")

    agent = agent.copy()
    diversity = diversity.copy()

    agent["image_id"] = agent["image_id"].astype(str)
    diversity["image_id"] = diversity["image_id"].astype(str)

    agent["mmsi"] = agent["mmsi"].astype(str)
    diversity["mmsi"] = diversity["mmsi"].astype(str)

    if not (agent["split"].str.lower() == "agent").all():
        raise ValueError("Non-Agent records found in Agent metadata.")

    # Check that both files contain exactly the same candidates.
    agent_ids = set(agent["image_id"])
    diversity_ids = set(diversity["image_id"])

    if agent_ids != diversity_ids:
        raise ValueError(
            "Agent and diversity files contain different image IDs. "
            f"Missing from diversity: {len(agent_ids - diversity_ids)}; "
            f"extra in diversity: {len(diversity_ids - agent_ids)}"
        )

    # Check MMSI consistency.
    merged_mmsi = agent[
        ["image_id", "mmsi"]
    ].merge(
        diversity[["image_id", "mmsi"]],
        on="image_id",
        suffixes=("_agent", "_diversity"),
        validate="one_to_one",
    )

    if not (
        merged_mmsi["mmsi_agent"]
        == merged_mmsi["mmsi_diversity"]
    ).all():
        raise ValueError("MMSI mismatch between input files.")

    numeric_columns = (
        CLASS_PROBABILITY_COLUMNS
        + [
            "prediction_entropy",
            "resnet18_cosine_image_level",
            "msssim_image_level",
        ]
    )

    for column in numeric_columns:

        values = pd.to_numeric(
            agent[column] if column in agent.columns
            else diversity[column],
            errors="coerce"
        )

        if values.isna().any():
            raise ValueError(
                f"Missing or invalid numeric values in {column}."
            )

        if not np.isfinite(values.to_numpy()).all():
            raise ValueError(
                f"Non-finite values in {column}."
            )

    probabilities = agent[CLASS_PROBABILITY_COLUMNS].to_numpy(
        dtype=np.float64
    )

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Class probabilities outside [0, 1].")

    probability_sums = probabilities.sum(axis=1)

    if not np.allclose(probability_sums, 1.0, atol=1e-4):
        raise ValueError(
            "Class probabilities do not sum to approximately 1."
        )

    entropy = agent["prediction_entropy"].to_numpy(
        dtype=np.float64
    )

    if np.any(entropy < 0) or np.any(entropy > LOG_NUM_CLASSES + 1e-4):
        raise ValueError(
            "Entropy outside the expected natural-log range [0, log(3)]."
        )

    for column in [
        "resnet18_cosine_image_level",
        "msssim_image_level",
    ]:

        values = diversity[column].to_numpy(dtype=np.float64)

        if np.any(values < 0) or np.any(values > 1):
            raise ValueError(
                f"{column} contains values outside [0, 1]."
            )

    print("Input validation: PASS")

    return agent, diversity



# BUILD ALIGNED CANDIDATE TABLE


def build_candidate_table(agent, diversity):

    selected_diversity = diversity[
        [
            "image_id",
            "resnet18_cosine_image_level",
            "msssim_image_level",
        ]
    ]

    table = agent.merge(
        selected_diversity,
        on="image_id",
        how="inner",
        validate="one_to_one",
        sort=False,
    )

    if len(table) != len(agent):
        raise ValueError("Candidate alignment failed.")

    return table.reset_index(drop=True)



# BUILD RAW STATE


def build_raw_states(table, selected_mmsi=None):

    if selected_mmsi is None:
        selected_mmsi = []

    selected_counts = {}

    for mmsi in selected_mmsi:
        mmsi = str(mmsi)
        selected_counts[mmsi] = (
            selected_counts.get(mmsi, 0) + 1
        )

    vessel_history = np.array([
        min(
            selected_counts.get(str(mmsi), 0),
            MAX_VESSEL_HISTORY
        ) / MAX_VESSEL_HISTORY
        for mmsi in table["mmsi"]
    ], dtype=np.float32)

    probabilities = table[
        CLASS_PROBABILITY_COLUMNS
    ].to_numpy(dtype=np.float32)

    entropy = (
        table["prediction_entropy"].to_numpy(dtype=np.float32)
        / LOG_NUM_CLASSES
    )

    resnet_diversity = table[
        "resnet18_cosine_image_level"
    ].to_numpy(dtype=np.float32)

    msssim_diversity = table[
        "msssim_image_level"
    ].to_numpy(dtype=np.float32)

    states = np.column_stack([
        probabilities,
        entropy,
        resnet_diversity,
        msssim_diversity,
        vessel_history,
    ]).astype(np.float32)

    if states.shape != (len(table), 7):
        raise ValueError(
            f"Unexpected state shape: {states.shape}"
        )

    if not np.isfinite(states).all():
        raise ValueError("State matrix contains invalid values.")

    return states



# BUILD NORMALIZED STATE


def normalize_states(raw_states):

    """
    All seven features are represented on approximately [0, 1].

    Probabilities are already in [0, 1].
    Entropy is divided by log(3).
    Cosine and MS-SSIM distances are already in [0, 1].
    Vessel history is capped and scaled by MAX_VESSEL_HISTORY.
    """

    normalized = raw_states.copy()

    if np.any(normalized < 0) or np.any(normalized > 1.0001):
        raise ValueError(
            "Normalized state contains values outside [0, 1]."
        )

    return normalized



# BUILD EPISODE CONTEXT


def build_episode_context(
    round_index,
    selected_count,
    total_budget,
    selected_mmsi=None,
):

    if selected_mmsi is None:
        selected_mmsi = []

    if total_budget <= 0:
        raise ValueError("Total budget must be positive.")

    if round_index < 0 or selected_count < 0:
        raise ValueError("Episode counters cannot be negative.")

    if selected_count > total_budget:
        raise ValueError("Selected count exceeds total budget.")

    return {
        "round_index": int(round_index),
        "selected_count": int(selected_count),
        "total_budget": int(total_budget),
        "remaining_budget": int(total_budget - selected_count),
        "budget_fraction_used": float(
            selected_count / total_budget
        ),
        "selected_mmsi": [str(x) for x in selected_mmsi],
    }



# SAVE INITIAL CANDIDATE STATES


def save_candidate_states(table, raw_states, normalized_states):

    metadata = table[
        ["image_id", "mmsi"]
    ].copy()

    metadata["predicted_class"] = table["predicted_class"]

    metadata.to_csv(
        OUTPUT_DIR / "candidate_state_metadata.csv",
        index=False
    )

    np.save(
        OUTPUT_DIR / "candidate_states_raw.npy",
        raw_states
    )

    np.save(
        OUTPUT_DIR / "candidate_states_normalized.npy",
        normalized_states
    )

    with open(
        OUTPUT_DIR / "state_feature_names.json",
        "w"
    ) as f:
        json.dump(FEATURE_NAMES, f, indent=4)

    with open(
        OUTPUT_DIR / "state_configuration.json",
        "w"
    ) as f:
        json.dump({
            "num_candidates": int(len(table)),
            "state_dimension": 7,
            "feature_names": FEATURE_NAMES,
            "max_vessel_history": MAX_VESSEL_HISTORY,
            "entropy_normalization": "natural entropy / log(3)",
            "agent_ground_truth_labels_used": False,
        }, f, indent=4)



# MAIN


def main():

    print("=" * 65)
    print("RAL CANDIDATE STATE BUILDER")
    print("=" * 65)

    agent, diversity = load_agent_inputs()

    agent, diversity = validate_agent_inputs(
        agent,
        diversity
    )

    table = build_candidate_table(agent, diversity)

    # Initial state: no Agent candidates have been selected.
    raw_states = build_raw_states(table)

    normalized_states = normalize_states(raw_states)

    save_candidate_states(
        table,
        raw_states,
        normalized_states
    )

    print("\nSTATE BUILDING COMPLETE")
    print("-" * 65)

    print("Candidate count:", len(table))
    print("State dimension:", raw_states.shape[1])
    print("State matrix:", raw_states.shape)

    print("\nFeature order:")
    for index, name in enumerate(FEATURE_NAMES):
        print(f"{index}: {name}")

    print("\nInitial state statistics:")
    print("Minimum:", normalized_states.min())
    print("Maximum:", normalized_states.max())
    print("Mean:", normalized_states.mean())

    print("\nSaved outputs:")
    print(OUTPUT_DIR / "candidate_state_metadata.csv")
    print(OUTPUT_DIR / "candidate_states_raw.npy")
    print(OUTPUT_DIR / "candidate_states_normalized.npy")
    print(OUTPUT_DIR / "state_feature_names.json")
    print(OUTPUT_DIR / "state_configuration.json")


if __name__ == "__main__":
    main()

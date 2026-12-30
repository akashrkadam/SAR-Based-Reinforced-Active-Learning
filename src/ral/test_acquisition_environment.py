
import numpy as np
import pandas as pd

from collections import Counter

from src.ral.acquisition_environment import (
    RALAcquisitionEnvironment,
)


# ============================================================
# TEST HELPERS
# ============================================================

def create_test_predictions(image_ids):
    """
    Generate valid synthetic three-class predictions.

    Used only to test dynamic state construction.
    These are not real classifier predictions or labels.
    """

    probability_templates = np.array([
        [0.70, 0.20, 0.10],  # Cargo
        [0.20, 0.70, 0.10],  # Fishing
        [0.20, 0.20, 0.60],  # Tanker
    ], dtype=np.float32)

    class_names = np.array([
        "Cargo",
        "Fishing",
        "Tanker",
    ])

    probabilities = probability_templates[
        np.arange(len(image_ids)) % 3
    ]

    predicted_classes = class_names[
        np.argmax(probabilities, axis=1)
    ]

    # Calculate natural-log entropy.
    entropy = -np.sum(
        probabilities * np.log(probabilities),
        axis=1,
    )

    predictions = pd.DataFrame({
        "image_id": [str(x) for x in image_ids],
        "predicted_class": predicted_classes,
        "prob_Cargo": probabilities[:, 0],
        "prob_Fishing": probabilities[:, 1],
        "prob_Tanker": probabilities[:, 2],
        "prediction_entropy": entropy,
    })

    return predictions


def check_dynamic_entropy(env, predictions):
    """
    Check A:
    Verify that dynamically updated entropy is normalized
    using entropy / log(3).
    """

    observation = env.get_observation()

    prediction_lookup = (
        predictions
        .assign(image_id=lambda df: df["image_id"].astype(str))
        .set_index("image_id")
    )

    observation_ids = [
        str(image_id)
        for image_id in observation["image_ids"]
    ]

    expected_raw_entropy = prediction_lookup.loc[
        observation_ids,
        "prediction_entropy",
    ].to_numpy(dtype=np.float32)

    expected_normalized_entropy = (
        expected_raw_entropy / np.log(3.0)
    )

    actual_normalized_entropy = (
        observation["states"][:, 3]
    )

    np.testing.assert_allclose(
        actual_normalized_entropy,
        expected_normalized_entropy,
        atol=1e-6,
    )

    assert np.all(actual_normalized_entropy >= 0.0)

    assert np.all(
        actual_normalized_entropy <= 1.0 + 1e-6
    )

    print("[PASS] Dynamic entropy normalization")

    return observation


def check_vessel_history(env, observation):
    """
    Check B:
    Verify that vessel-history state values exactly match
    the acquisition history.
    """

    history_counts = Counter(
        str(mmsi)
        for mmsi in env.selected_mmsi_history
    )

    expected_history = np.array([
        min(
            history_counts.get(str(mmsi), 0),
            3,
        ) / 3.0
        for mmsi in observation["mmsi"]
    ], dtype=np.float32)

    actual_history = observation["states"][:, 6]

    np.testing.assert_allclose(
        actual_history,
        expected_history,
        atol=1e-6,
    )

    assert np.all(actual_history >= 0.0)

    assert np.all(actual_history <= 1.0)

    print("[PASS] Dynamic vessel-history update")



# MAIN ENVIRONMENT VALIDATION

def main():

    print("=" * 65)
    print("TESTING RAL ACQUISITION ENVIRONMENT")
    print("=" * 65)

    env = RALAcquisitionEnvironment(
        batch_size=16,
        acquisition_budget=32,
    )

    
    # 1. Initial state
    

    observation = env.get_observation()

    assert len(observation["image_ids"]) == 412

    assert observation["states"].shape == (412, 7)

    assert env.selected_count == 0

    assert len(env.labeled_pool) == 207

    print("\n[PASS] Initial episode state")

    print("Initial labeled pool:", len(env.labeled_pool))

    print("Initial candidates:", len(env.candidates))

    
    # 2. Dynamic entropy normalization - Check A
    

    print("\n[TEST] Dynamic entropy normalization")

    candidate_predictions = create_test_predictions(
        observation["image_ids"]
    )

    env.update_candidate_predictions(
        candidate_predictions
    )

    observation = check_dynamic_entropy(
        env,
        candidate_predictions,
    )

    
    # 3. First acquisition round
    

    scores = observation["states"][:, 3]

    next_obs, annotations, reward, info = env.step(
        scores
    )

    assert info["selected_count"] == 16

    assert len(annotations) == 16

    assert len(env.labeled_pool) == 223

    assert len(env.candidates) == 396

    assert reward is None

    assert len(set(info["selected_mmsi"])) == 16

    print("\n[PASS] First acquisition round")

    print("Selected:", info["selected_count"])

    print("Labeled pool:", info["labeled_pool_size"])

    print("Remaining candidates:", info["remaining_candidates"])

    
    # 4. Vessel-history update - Check B
    

    print("\n[TEST] Vessel-history validation")

    check_vessel_history(
        env,
        next_obs,
    )

    
    # 5. Second acquisition round
    

    scores = next_obs["states"][:, 3]

    next_obs, annotations, reward, info = env.step(
        scores
    )

    assert info["round"] == 2

    assert info["total_selected"] == 32

    assert info["labeled_pool_size"] == 239

    assert info["remaining_candidates"] == 380

    assert info["done"] is True

    # Verify vessel history after the second round too.
    check_vessel_history(
        env,
        next_obs,
    )

    print("\n[PASS] Second acquisition round")

    print("Total selected:", info["total_selected"])

    print("Labeled pool:", info["labeled_pool_size"])

    print("Episode completed:", info["done"])

    
    # 6. No further action after completion
    

    try:

        env.step(
            np.zeros(len(env.candidates))
        )

        raise AssertionError(
            "Completed episode should reject another step."
        )

    except RuntimeError:

        print(
            "[PASS] Completed episode rejects further actions"
        )

    
    # 7. Final consistency
    

    assert env.oracle.revealed_count == 32

    assert env.selected_count == 32

    assert len(env.labeled_pool) == 207 + 32

    print("\n" + "=" * 65)

    print("ALL ENVIRONMENT TESTS PASSED")

    print("=" * 65)


# ============================================================
# TEST SCORE-BASED SELECTED EXECUTION
# ============================================================

def test_step_selected():

    print("\n[TEST] Selected-batch execution")

    env = RALAcquisitionEnvironment(
        batch_size=16,
        acquisition_budget=32,
    )

    observation = env.get_observation()

    selected_ids = observation["image_ids"][:16]

    next_obs, annotations, reward, info = (
        env.step_selected(selected_ids)
    )

    assert len(annotations) == 16

    assert info["selected_count"] == 16

    assert env.selected_count == 16

    assert len(env.candidates) == 396

    assert len(set(info["selected_mmsi"])) == 16

    assert set(info["selected_image_ids"]) == set(selected_ids)

    assert reward is None

    check_vessel_history(
        env,
        next_obs,
    )

    print("[PASS] Selected-batch execution")


# ============================================================
# TEST PPO SELECTED EXECUTION
# ============================================================

def test_ppo_selected_execution():

    print("\n[TEST] PPO selected-batch execution")

    env = RALAcquisitionEnvironment(
        batch_size=16,
        acquisition_budget=32,
    )

    observation = env.get_observation()

    selected_ids = observation["image_ids"][:16]

    next_obs, annotations, reward, info = (
        env.step_selected(selected_ids)
    )

    assert len(annotations) == 16

    assert env.selected_count == 16

    assert len(env.candidates) == 396

    assert len(set(info["selected_mmsi"])) == 16

    assert set(info["selected_image_ids"]) == set(selected_ids)

    assert reward is None

    check_vessel_history(
        env,
        next_obs,
    )

    print("[PASS] PPO selected-batch execution")


# ============================================================
# RUN ALL TESTS
# ============================================================

if __name__ == "__main__":

    main()

    test_step_selected()

    test_ppo_selected_execution()

    print("\n" + "=" * 65)

    print("ALL RAL ENVIRONMENT VALIDATION TESTS PASSED")

    print("=" * 65)

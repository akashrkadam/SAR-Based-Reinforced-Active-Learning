
from pathlib import Path

import pandas as pd

from src.ral.acquisition_environment import (
    RALAcquisitionEnvironment,
)
from src.ral.classifier_updater import (
    LightweightClassifierUpdater,
)
from src.ral.validation_evaluator import (
    ValidationEvaluator,
)



# CONFIGURATION


BATCH_SIZE = 16
ACQUISITION_BUDGET = 32

OUTPUT_DIR = Path("outputs/ral/validation")
COMPARISON_PATH = OUTPUT_DIR / "validation_comparison.csv"

# Current acquisition strategy:
# Use updated classifier prediction entropy.
ACQUISITION_FEATURE_INDEX = 3



# REFRESH DYNAMIC CANDIDATE PREDICTIONS


def refresh_candidate_predictions(env, updater):
    """
    Predict probabilities for all remaining Agent candidates
    and update their dynamic state features.

    Dynamic features:
        0: Cargo probability
        1: Fishing probability
        2: Tanker probability
        3: Prediction entropy

    Static features:
        4: ResNet-18 diversity
        5: MS-SSIM diversity

    Feature 6 (vessel history) is updated by the environment.
    """

    observation = env.get_observation()

    candidate_ids = observation["image_ids"]

    if not candidate_ids:
        print("No remaining candidates to refresh.")
        return observation

    # Generate predictions using the CURRENT classifier.
    predictions = updater.predict(candidate_ids)

    # Update probabilities and entropy inside the environment.
    env.update_candidate_predictions(predictions)

    # Retrieve the refreshed observation.
    updated_observation = env.get_observation()

    print("\nDynamic candidate predictions refreshed.")
    print("Remaining candidates:", len(candidate_ids))
    print(
        "Mean updated entropy:",
        round(
            float(
                updated_observation["states"][
                    :, ACQUISITION_FEATURE_INDEX
                ].mean()
            ),
            4,
        ),
    )

    return updated_observation



# VALIDATION EVALUATION


def evaluate_stage(evaluator, updater, stage_name):
    """
    Evaluate the current lightweight classifier
    using the held-out Validation split.
    """

    print("\n" + "=" * 65)
    print(f"VALIDATION EVALUATION: {stage_name}")
    print("=" * 65)

    metrics = evaluator.evaluate(
        updater=updater,
        stage=stage_name,
    )

    if metrics is not None:
        print("\nValidation metrics:")
        print(metrics)

    return metrics



# SAVE STAGE COMPARISON


def save_comparison(stage_results):
    """
    Save scalar validation metrics from each acquisition stage.
    """

    rows = []

    for stage_name, metrics in stage_results:

        if not isinstance(metrics, dict):
            continue

        row = {"stage": stage_name}

        # Keep scalar metrics only.
        for key, value in metrics.items():

            if isinstance(value, (int, float)):
                row[key] = value

        if len(row) > 1:
            rows.append(row)

    if not rows:
        print(
            "\nNo scalar metrics returned by evaluator. "
            "Individual evaluation files remain available."
        )
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        COMPARISON_PATH,
        index=False,
    )

    print("\nValidation comparison saved:")
    print(COMPARISON_PATH)

    print("\nStage comparison:")
    print(comparison.to_string(index=False))



# MAIN EXPERIMENT


def main():

    print("\n" + "=" * 65)
    print("DYNAMIC ACTIVE LEARNING VALIDATION EXPERIMENT")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Initialize acquisition environment
    # --------------------------------------------------------

    env = RALAcquisitionEnvironment(
        batch_size=BATCH_SIZE,
        acquisition_budget=ACQUISITION_BUDGET,
    )

    # --------------------------------------------------------
    # 2. Initialize lightweight classifier updater
    # --------------------------------------------------------

    updater = LightweightClassifierUpdater()

    # --------------------------------------------------------
    # 3. Initialize validation evaluator
    # --------------------------------------------------------

    evaluator = ValidationEvaluator()

    stage_results = []

    # --------------------------------------------------------
    # 4. Initial classifier training using Seed pool
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("INITIAL CLASSIFIER TRAINING")
    print("=" * 65)

    initial_fit = updater.fit()

    print("\nInitial training summary:")
    print(initial_fit)

    # --------------------------------------------------------
    # 5. Evaluate initial classifier
    # --------------------------------------------------------

    stage_name = "Stage_0_Seed"

    metrics = evaluate_stage(
        evaluator,
        updater,
        stage_name,
    )

    stage_results.append(
        (stage_name, metrics)
    )

    # --------------------------------------------------------
    # 6. Generate initial dynamic predictions
    # --------------------------------------------------------

    observation = refresh_candidate_predictions(
        env,
        updater,
    )

    # --------------------------------------------------------
    # 7. Acquisition loop
    # --------------------------------------------------------

    while not env.done:

        print("\n" + "=" * 65)
        print(
            f"ACQUISITION ROUND {env.round_index + 1}"
        )
        print("=" * 65)

        candidate_states = observation["states"]

        # ----------------------------------------------------
        # Select using CURRENT classifier entropy.
        # ----------------------------------------------------

        acquisition_scores = candidate_states[
            :, ACQUISITION_FEATURE_INDEX
        ]

        print(
            "Candidates before acquisition:",
            len(observation["image_ids"]),
        )

        print(
            "Mean acquisition entropy:",
            round(float(acquisition_scores.mean()), 4),
        )

        # ----------------------------------------------------
        # 8. Acquire samples and reveal their labels
        # ----------------------------------------------------

        (
            next_observation,
            annotations,
            reward,
            info,
        ) = env.step(acquisition_scores)

        print("\nAcquisition completed.")
        print("Selected samples:", info["selected_count"])
        print("Total selected:", info["total_selected"])
        print("Remaining candidates:", info["remaining_candidates"])
        print("Labeled pool size:", info["labeled_pool_size"])

        # ----------------------------------------------------
        # 9. Retrain classifier with newly revealed labels
        # ----------------------------------------------------

        print("\nRetraining lightweight classifier...")

        update_summary = updater.update(annotations)

        print("\nClassifier update summary:")
        print(update_summary)

        # ----------------------------------------------------
        # 10. Evaluate updated classifier on Validation
        # ----------------------------------------------------

        stage_name = (
            f"Stage_{env.round_index}_After_"
            f"{env.selected_count}"
        )

        metrics = evaluate_stage(
            evaluator,
            updater,
            stage_name,
        )

        stage_results.append(
            (stage_name, metrics)
        )

        # ----------------------------------------------------
        # 11. Refresh remaining candidate predictions
        # ----------------------------------------------------

        if not env.done:

            print(
                "\nRefreshing predictions using "
                "the newly trained classifier..."
            )

            observation = refresh_candidate_predictions(
                env,
                updater,
            )

        else:

            print("\nAcquisition budget completed.")

    # --------------------------------------------------------
    # 12. Save experiment comparison
    # --------------------------------------------------------

    save_comparison(stage_results)

    # --------------------------------------------------------
    # 13. Final experiment summary
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETED")
    print("=" * 65)

    print("Initial Seed samples:", len(env.labeled_pool) - env.selected_count)
    print("Agent samples acquired:", env.selected_count)
    print("Final labeled pool:", len(env.labeled_pool))
    print("Remaining Agent candidates:", len(env.candidates))
    print("Acquisition rounds:", env.round_index)

    print("\nValidation stages completed:")

    for stage_name, _ in stage_results:
        print("-", stage_name)

    print("\nValidation outputs:")
    print(OUTPUT_DIR)

    print("\nDynamic active learning experiment finished.")



# ENTRY POINT


if __name__ == "__main__":
    main()

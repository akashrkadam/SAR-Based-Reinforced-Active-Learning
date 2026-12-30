
from src.ral.acquisition_environment import (
    RALAcquisitionEnvironment,
)

from src.ral.classifier_updater import (
    LightweightClassifierUpdater,
)


def main():

    print("=" * 65)
    print("TESTING LIGHTWEIGHT CLASSIFIER UPDATER")
    print("=" * 65)

    
    # 1. Initialize environment and classifier
    

    env = RALAcquisitionEnvironment(
        batch_size=16,
        acquisition_budget=32,
    )

    updater = LightweightClassifierUpdater()

    
    # 2. Initial training on Seed pool
    

    initial_result = updater.fit()

    assert initial_result["labeled_samples"] == 207

    print("\n[PASS] Initial Seed training")
    print(initial_result)

    observation = env.get_observation()

    # Predict the initial Agent candidates
    initial_predictions = updater.predict(
        observation["image_ids"]
    )

    assert len(initial_predictions) == 412

    print("\n[PASS] Initial Agent predictions")
    print("Predictions:", len(initial_predictions))

    
    # 3. First acquisition and classifier update
    

    scores = observation["states"][:, 3]

    next_observation, annotations, reward, info = env.step(
        scores
    )

    first_result = updater.update(annotations)

    assert first_result["labeled_samples"] == 223

    print("\n[PASS] First classifier update")
    print(first_result)

    first_predictions = updater.predict(
        next_observation["image_ids"]
    )

    assert len(first_predictions) == 396

    print("\n[PASS] Updated predictions")
    print("Remaining predictions:", len(first_predictions))

    
    # 4. Second acquisition and classifier update
    

    observation = next_observation

    scores = observation["states"][:, 3]

    next_observation, annotations, reward, info = env.step(
        scores
    )

    second_result = updater.update(annotations)

    assert second_result["labeled_samples"] == 239

    print("\n[PASS] Second classifier update")
    print(second_result)

    
    # 5. Final prediction check
    

    final_predictions = updater.predict(
        next_observation["image_ids"]
    )

    assert len(final_predictions) == 380

    probability_columns = [
        "prob_Cargo",
        "prob_Fishing",
        "prob_Tanker",
    ]

    probability_sums = final_predictions[
        probability_columns
    ].sum(axis=1)

    assert (
        abs(probability_sums - 1.0) < 1e-5
    ).all()

    assert final_predictions[
        "prediction_entropy"
    ].between(0, 1.1).all()

    print("\n[PASS] Final probability validation")
    print("Remaining candidates:", len(final_predictions))
    print("Probability sums:", probability_sums.head().tolist())

    
    # 6. Label isolation checks
    

    assert len(updater.annotated_agent_ids) == 32

    assert len(updater.training_ids) == 239

    assert not (
        set(next_observation["image_ids"])
        & updater.annotated_agent_ids
    )

    print("\n[PASS] Annotation isolation")
    print("Annotated Agent samples:", len(updater.annotated_agent_ids))
    print("Total labeled samples:", len(updater.training_ids))

    print("\n" + "=" * 65)
    print("ALL CLASSIFIER UPDATER TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()

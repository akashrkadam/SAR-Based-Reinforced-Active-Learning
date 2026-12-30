
from src.ral.classifier_updater import LightweightClassifierUpdater
from src.ral.validation_evaluator import ValidationEvaluator


def main():

    print("=" * 60)
    print("TESTING VALIDATION EVALUATOR")
    print("=" * 60)

    updater = LightweightClassifierUpdater()
    updater.fit()

    evaluator = ValidationEvaluator()

    # Test reward subset
    reward_results = evaluator.evaluate(
        updater,
        stage="evaluator_test_initial",
        subset="reward",
    )

    # Test monitoring subset
    monitor_results = evaluator.evaluate(
        updater,
        stage="evaluator_test_initial",
        subset="monitor",
    )

    assert reward_results["evaluation_samples"] == 299
    assert monitor_results["evaluation_samples"] == 129

    assert 0.0 <= reward_results["macro_f1"] <= 1.0
    assert 0.0 <= monitor_results["macro_f1"] <= 1.0

    print("\n[PASS] Reward evaluation")
    print("[PASS] Monitoring evaluation")
    print("[PASS] Evaluation sample counts")

    print("\nALL VALIDATION EVALUATOR TESTS PASSED.")


if __name__ == "__main__":
    main()

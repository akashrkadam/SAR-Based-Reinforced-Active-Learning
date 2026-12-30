
import torch
import torch.nn as nn

from src.models.custom_cnn import CustomCNN
from src.preprocessing.prepare_data import create_dataloaders

from src.training.train_custom_cnn import (
    evaluate,
    save_evaluation_results,
    OUTPUT_DIR,
    CHECKPOINT_DIR,
    DEVICE,
)


def main():

    torch.set_num_threads(4)

    # Load existing data loaders
    loaders, class_weights = create_dataloaders()

    test_loader = loaders["test"]

    # Initialize model
    model = CustomCNN(num_classes=3).to(DEVICE)

    # Load our own locally generated checkpoint
    checkpoint = torch.load(
        CHECKPOINT_DIR / "best_model.pth",
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    print("Loaded checkpoint from epoch:", checkpoint["epoch"])
    print("Best validation Macro-F1:",
          checkpoint["best_val_macro_f1"])

    # Evaluation loss
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(DEVICE)
    )

    # Final test evaluation
    test_loss, test_metrics, test_results = evaluate(
        model,
        test_loader,
        criterion
    )

    print("\n========== FINAL TEST RESULTS ==========")

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test Macro-F1: {test_metrics['macro_f1']:.4f}")
    print(f"Test Macro-Precision: {test_metrics['macro_precision']:.4f}")
    print(f"Test Macro-Recall: {test_metrics['macro_recall']:.4f}")

    print("\n========== PER-CLASS METRICS ==========")

    for i, name in enumerate(["Cargo", "Fishing", "Tanker"]):

        print(
            f"{name:10s} | "
            f"Precision: {test_metrics['class_precision'][i]:.4f} | "
            f"Recall: {test_metrics['class_recall'][i]:.4f} | "
            f"F1: {test_metrics['class_f1'][i]:.4f}"
        )

    print("\n========== CONFUSION MATRIX ==========")

    save_evaluation_results(
        test_results,
        prefix="test"
    )

    print("\nTest evaluation completed.")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

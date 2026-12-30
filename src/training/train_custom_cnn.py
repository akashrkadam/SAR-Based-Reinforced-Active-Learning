
from pathlib import Path
import copy
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

from src.models.custom_cnn import CustomCNN
from src.preprocessing.prepare_data import create_dataloaders



# CONFIGURATION


SEED = 42

BATCH_SIZE = 4
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

MAX_EPOCHS = 50
PATIENCE = 8

DEVICE = torch.device("cpu")

CLASS_NAMES = ["Cargo", "Fishing", "Tanker"]

OUTPUT_DIR = Path("outputs/custom_cnn")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)



# REPRODUCIBILITY


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)



# METRIC CALCULATION


def calculate_metrics(y_true, y_pred):

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            zero_division=0
        )
    )

    return {
        "accuracy": accuracy,
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
        "macro_f1": f1.mean(),
        "class_precision": precision,
        "class_recall": recall,
        "class_f1": f1,
    }



# TRAINING FUNCTION


def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    all_labels = []
    all_predictions = []

    for batch in loader:

        images = batch["image"].to(DEVICE)
        labels = batch["label"].to(DEVICE)

        optimizer.zero_grad()

        logits = model(images)

        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(logits, dim=1)

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predictions.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    return epoch_loss, metrics



# EVALUATION FUNCTION


def evaluate(model, loader, criterion):

    model.eval()

    running_loss = 0.0

    all_labels = []
    all_predictions = []
    all_probabilities = []

    all_image_ids = []
    all_mmsi = []

    inference_start = time.perf_counter()

    with torch.no_grad():

        for batch in loader:

            images = batch["image"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            logits = model(images)

            loss = criterion(logits, labels)

            probabilities = torch.softmax(logits, dim=1)

            predictions = torch.argmax(logits, dim=1)

            running_loss += loss.item() * images.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

            all_image_ids.extend(batch["image_id"])
            all_mmsi.extend(batch["mmsi"])

    inference_time = time.perf_counter() - inference_start

    epoch_loss = running_loss / len(loader.dataset)

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    results = {
        "labels": np.array(all_labels),
        "predictions": np.array(all_predictions),
        "probabilities": np.array(all_probabilities),
        "image_ids": all_image_ids,
        "mmsi": all_mmsi,
        "inference_time": inference_time,
    }

    return epoch_loss, metrics, results



# SAVE EVALUATION RESULTS


def save_evaluation_results(results, prefix):

    y_true = results["labels"]
    y_pred = results["predictions"]

    # Save individual predictions.
    prediction_df = pd.DataFrame({
        "image_id": results["image_ids"],
        "mmsi": results["mmsi"],
        "true_label": [
            CLASS_NAMES[i] for i in y_true
        ],
        "predicted_label": [
            CLASS_NAMES[i] for i in y_pred
        ],
        "correct": y_true == y_pred,
        "prob_Cargo": results["probabilities"][:, 0],
        "prob_Fishing": results["probabilities"][:, 1],
        "prob_Tanker": results["probabilities"][:, 2],
    })

    prediction_df.to_csv(
        OUTPUT_DIR / f"{prefix}_predictions.csv",
        index=False
    )

    # Save confusion matrix.
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2]
    )

    cm_df = pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    cm_df.to_csv(
        OUTPUT_DIR / f"{prefix}_confusion_matrix.csv"
    )

    # Save classification report.
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR / f"{prefix}_classification_report.csv"
    )

    print("\nConfusion Matrix:")
    print(cm_df)

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        zero_division=0
    ))



# MAIN


def main():

    set_seed(SEED)

    torch.set_num_threads(4)

    print("=" * 60)
    print("CUSTOM CNN BASELINE TRAINING")
    print("=" * 60)

    print("Device:", DEVICE)
    print("Maximum epochs:", MAX_EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    loaders, class_weights = create_dataloaders()

    train_loader = loaders["seed"]
    validation_loader = loaders["validation"]
    test_loader = loaders["test"]

    print("\nDataset sizes:")
    print("Seed:", len(train_loader.dataset))
    print("Validation:", len(validation_loader.dataset))
    print("Test:", len(test_loader.dataset))

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = CustomCNN(num_classes=3).to(DEVICE)

    print("\nModel parameters:",
          f"{sum(p.numel() for p in model.parameters()):,}")

    # --------------------------------------------------------
    # LOSS AND OPTIMIZER
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(DEVICE)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    best_macro_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    patience_counter = 0

    history = []

    training_start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):

        epoch_start = time.perf_counter()

        train_loss, train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_metrics, _ = evaluate(
            model,
            validation_loader,
            criterion
        )

        epoch_time = time.perf_counter() - epoch_start

        print(f"\nEpoch [{epoch}/{MAX_EPOCHS}]")

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Macro-F1: {train_metrics['macro_f1']:.4f}"
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_metrics['accuracy']:.4f} | "
            f"Val Macro-F1: {val_metrics['macro_f1']:.4f}"
        )

        print(
            "Validation class recall:",
            {
                name: round(float(recall), 4)
                for name, recall in zip(
                    CLASS_NAMES,
                    val_metrics["class_recall"]
                )
            }
        )

        print(f"Epoch time: {epoch_time:.2f}s")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_cargo_recall": val_metrics["class_recall"][0],
            "val_fishing_recall": val_metrics["class_recall"][1],
            "val_tanker_recall": val_metrics["class_recall"][2],
            "epoch_time_seconds": epoch_time,
        })

        # ----------------------------------------------------
        # CHECKPOINT SELECTION
        # Primary: Macro-F1
        # Tie-breaker: Validation loss
        # ----------------------------------------------------

        improved = (
            val_metrics["macro_f1"] > best_macro_f1
            or (
                np.isclose(
                    val_metrics["macro_f1"],
                    best_macro_f1
                )
                and val_loss < best_val_loss
            )
        )

        if improved:

            best_macro_f1 = val_metrics["macro_f1"]
            best_val_loss = val_loss
            best_epoch = epoch

            patience_counter = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": copy.deepcopy(
                        model.state_dict()
                    ),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_macro_f1": best_macro_f1,
                    "best_val_loss": best_val_loss,
                    "class_names": CLASS_NAMES,
                    "seed": SEED,
                },
                CHECKPOINT_DIR / "best_model.pth"
            )

            print("Best checkpoint saved.")

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

    total_training_time = (
        time.perf_counter() - training_start
    )

    # --------------------------------------------------------
    # SAVE TRAINING HISTORY
    # --------------------------------------------------------

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        OUTPUT_DIR / "training_history.csv",
        index=False
    )

    print("\nTraining completed.")
    print("Best epoch:", best_epoch)
    print("Best validation Macro-F1:", round(best_macro_f1, 4))
    print("Total training time:", round(total_training_time, 2), "seconds")

    # --------------------------------------------------------
    # FINAL TEST EVALUATION
    # Load best checkpoint and evaluate test ONCE.
    # --------------------------------------------------------

    checkpoint = torch.load(
        CHECKPOINT_DIR / "best_model.pth",
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("\nEvaluating final test set...")

    test_loss, test_metrics, test_results = evaluate(
        model,
        test_loader,
        criterion
    )

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)

    print("Test Loss:", round(test_loss, 4))
    print("Test Accuracy:", round(test_metrics["accuracy"], 4))
    print("Test Macro-F1:", round(test_metrics["macro_f1"], 4))
    print("Test Macro-Precision:", round(test_metrics["macro_precision"], 4))
    print("Test Macro-Recall:", round(test_metrics["macro_recall"], 4))

    print("\nPer-class metrics:")

    for i, class_name in enumerate(CLASS_NAMES):

        print(
            f"{class_name:10s} | "
            f"Precision: {test_metrics['class_precision'][i]:.4f} | "
            f"Recall: {test_metrics['class_recall'][i]:.4f} | "
            f"F1: {test_metrics['class_f1'][i]:.4f}"
        )

    print(
        "\nTest inference time:",
        round(test_results["inference_time"], 2),
        "seconds"
    )

    print(
        "Average inference time per image:",
        round(
            test_results["inference_time"] /
            len(test_loader.dataset) * 1000,
            3
        ),
        "ms"
    )

    save_evaluation_results(
        test_results,
        prefix="test"
    )

    # --------------------------------------------------------
    # SAVE SUMMARY
    # --------------------------------------------------------

    summary = {
        "model": "CustomCNN",
        "best_epoch": int(best_epoch),
        "best_validation_macro_f1": float(best_macro_f1),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_metrics["accuracy"]),
        "test_macro_f1": float(test_metrics["macro_f1"]),
        "test_macro_precision": float(test_metrics["macro_precision"]),
        "test_macro_recall": float(test_metrics["macro_recall"]),
        "training_time_seconds": float(total_training_time),
        "test_inference_time_seconds": float(
            test_results["inference_time"]
        ),
        "test_images": len(test_loader.dataset),
    }

    with open(
        OUTPUT_DIR / "baseline_summary.json",
        "w"
    ) as f:

        json.dump(summary, f, indent=4)

    print("\nAll baseline results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

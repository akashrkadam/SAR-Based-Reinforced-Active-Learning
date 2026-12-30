
import json
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from src.models.resnet18 import ResNet18SAR

# Import the existing data loaders and class weights.
# These names should match the variables exposed by prepare_data.py.
from src.preprocessing.prepare_data import create_dataloaders

loaders, class_weights = create_dataloaders()

seed_loader = loaders["seed"]
validation_loader = loaders["validation"]
test_loader = loaders["test"]


# DATA LOADERS


from src.preprocessing.prepare_data import create_dataloaders

loaders, class_weights = create_dataloaders()

seed_loader = loaders["seed"]
validation_loader = loaders["validation"]
test_loader = loaders["test"]

print("\nDataset sizes:")
print(f"Seed:       {len(seed_loader.dataset)}")
print(f"Validation: {len(validation_loader.dataset)}")
print(f"Test:       {len(test_loader.dataset)}")


# 1. CONFIGURATION


SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR = Path("outputs/resnet18")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

NUM_CLASSES = 3

# Stage 1: train classification head only
STAGE1_EPOCHS = 10
STAGE1_LR = 1e-3

# Stage 2: fine-tune layer4 and classification head
STAGE2_EPOCHS = 30
LAYER4_LR = 1e-5
CLASSIFIER_LR = 1e-4

WEIGHT_DECAY = 1e-4
PATIENCE = 6

CLASS_NAMES = ["Cargo", "Fishing", "Tanker"]

# CPU configuration
if DEVICE.type == "cpu":
    torch.set_num_threads(4)

print("=" * 60)
print("RESNET-18 SAR TRAINING")
print("=" * 60)
print(f"Device: {DEVICE}")
print(f"CPU threads: {torch.get_num_threads()}")
print(f"Output directory: {OUTPUT_DIR}")



# 2. REPRODUCIBILITY


def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)



# 3. CLASS WEIGHTS


class_weights = torch.as_tensor(
    class_weights,
    dtype=torch.float32
).to(DEVICE)

print("\nClass weights:")
for name, weight in zip(CLASS_NAMES, class_weights):
    print(f"{name}: {weight.item():.4f}")

criterion = nn.CrossEntropyLoss(weight=class_weights)



# 4. MODEL INITIALIZATION


model = ResNet18SAR(
    num_classes=NUM_CLASSES,
    dropout=0.4,
    pretrained=True
).to(DEVICE)

total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("\nModel information:")
print(f"Total parameters: {total_params:,}")
print(f"Initially trainable parameters: {trainable_params:,}")



# 5. METRIC CALCULATION


def calculate_metrics(labels, predictions):

    accuracy = accuracy_score(labels, predictions)

    precision = precision_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
    }



# 6. TRAINING AND VALIDATION FUNCTIONS


def train_one_epoch(model, loader, optimizer):

    model.train()

    running_loss = 0.0
    total_samples = 0

    for batch in loader:

        images = batch["image"].to(DEVICE)
        labels = batch["label"].to(DEVICE).long()

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size
        total_samples += batch_size

    return running_loss / total_samples


@torch.no_grad()
def evaluate(model, loader):

    model.eval()

    running_loss = 0.0
    total_samples = 0

    all_labels = []
    all_predictions = []

    for batch in loader:

        images = batch["image"].to(DEVICE)
        labels = batch["label"].to(DEVICE).long()

        logits = model(images)

        loss = criterion(logits, labels)

        predictions = torch.argmax(logits, dim=1)

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size
        total_samples += batch_size

        all_labels.extend(labels.cpu().numpy().tolist())
        all_predictions.extend(
            predictions.cpu().numpy().tolist()
        )

    average_loss = running_loss / total_samples

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    metrics["loss"] = float(average_loss)

    return metrics, all_labels, all_predictions



# 7. CHECKPOINT MANAGEMENT


best_val_f1 = -1.0
best_val_loss = float("inf")

best_checkpoint_path = CHECKPOINT_DIR / "best_model.pth"

history = []


def save_best_checkpoint(
    epoch,
    stage,
    val_metrics
):

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "epoch": int(epoch),
        "stage": str(stage),
        "val_macro_f1": float(val_metrics["macro_f1"]),
        "val_loss": float(val_metrics["loss"]),
        "class_names": CLASS_NAMES,
    }

    torch.save(
        checkpoint,
        best_checkpoint_path
    )



# 8. GENERIC TRAINING STAGE


def run_training_stage(
    stage_name,
    max_epochs,
    optimizer
):

    global best_val_f1
    global best_val_loss

    patience_counter = 0

    print("\n" + "=" * 60)
    print(stage_name)
    print("=" * 60)

    stage_start = time.time()

    for epoch in range(1, max_epochs + 1):

        epoch_start = time.time()

        train_loss = train_one_epoch(
            model,
            seed_loader,
            optimizer
        )

        val_metrics, _, _ = evaluate(
            model,
            validation_loader
        )

        epoch_time = time.time() - epoch_start

        current_f1 = val_metrics["macro_f1"]
        current_val_loss = val_metrics["loss"]

        # Save best model using validation Macro-F1.
        # If F1 ties, prefer lower validation loss.
        improved = (
            current_f1 > best_val_f1
            or (
                np.isclose(current_f1, best_val_f1)
                and current_val_loss < best_val_loss
            )
        )

        if improved:

            best_val_f1 = current_f1
            best_val_loss = current_val_loss

            save_best_checkpoint(
                epoch=epoch,
                stage=stage_name,
                val_metrics=val_metrics
            )

            patience_counter = 0

            checkpoint_status = "BEST CHECKPOINT SAVED"

        else:

            patience_counter += 1

            checkpoint_status = (
                f"No improvement ({patience_counter}/{PATIENCE})"
            )

        row = {
            "stage": stage_name,
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val_metrics["loss"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_precision": float(
                val_metrics["macro_precision"]
            ),
            "val_recall": float(
                val_metrics["macro_recall"]
            ),
            "val_macro_f1": float(current_f1),
            "epoch_time_seconds": float(epoch_time),
        }

        history.append(row)

        print(
            f"Epoch [{epoch:02d}/{max_epochs}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {current_val_loss:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val Macro-F1: {current_f1:.4f} | "
            f"Time: {epoch_time:.1f}s"
        )

        print(checkpoint_status)

        if patience_counter >= PATIENCE:

            print(
                f"\nEarly stopping triggered in {stage_name}."
            )
            break

    stage_time = time.time() - stage_start

    print(
        f"\n{stage_name} completed in "
        f"{stage_time / 60:.2f} minutes."
    )



# 9. STAGE 1: FROZEN BACKBONE


print("\nPreparing Stage 1...")

model.freeze_backbone()

# Only classifier parameters should be trainable.
stage1_trainable = [
    p for p in model.parameters()
    if p.requires_grad
]

print(
    "Stage 1 trainable parameters:",
    sum(p.numel() for p in stage1_trainable)
)

optimizer_stage1 = torch.optim.AdamW(
    stage1_trainable,
    lr=STAGE1_LR,
    weight_decay=WEIGHT_DECAY
)

run_training_stage(
    stage_name="Stage 1 - Frozen Backbone",
    max_epochs=STAGE1_EPOCHS,
    optimizer=optimizer_stage1
)



# 10. STAGE 2: FINE-TUNE LAYER4


print("\nPreparing Stage 2...")

model.unfreeze_layer4()

layer4_params = list(
    model.backbone.layer4.parameters()
)

classifier_params = list(
    model.classifier.parameters()
)

stage2_trainable_count = (
    sum(p.numel() for p in layer4_params)
    + sum(p.numel() for p in classifier_params)
)

print(
    "Stage 2 trainable parameters:",
    f"{stage2_trainable_count:,}"
)

optimizer_stage2 = torch.optim.AdamW(
    [
        {
            "params": layer4_params,
            "lr": LAYER4_LR
        },
        {
            "params": classifier_params,
            "lr": CLASSIFIER_LR
        },
    ],
    weight_decay=WEIGHT_DECAY
)

run_training_stage(
    stage_name="Stage 2 - Fine-tuning Layer4",
    max_epochs=STAGE2_EPOCHS,
    optimizer=optimizer_stage2
)



# 11. SAVE TRAINING HISTORY


history_df = pd.DataFrame(history)

history_path = OUTPUT_DIR / "training_history.csv"

history_df.to_csv(
    history_path,
    index=False
)

print(f"\nTraining history saved: {history_path}")



# 12. LOAD BEST CHECKPOINT


if not best_checkpoint_path.exists():
    raise FileNotFoundError(
        "No best checkpoint was created. Training failed."
    )

checkpoint = torch.load(
    best_checkpoint_path,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

print("\nBest checkpoint loaded:")
print(f"Stage: {checkpoint['stage']}")
print(f"Epoch: {checkpoint['epoch']}")
print(f"Validation Macro-F1: {checkpoint['val_macro_f1']:.4f}")
print(f"Validation Loss: {checkpoint['val_loss']:.4f}")



# 13. FINAL TEST EVALUATION


print("\n" + "=" * 60)
print("FINAL TEST EVALUATION")
print("=" * 60)

test_metrics, test_labels, test_predictions = evaluate(
    model,
    test_loader
)

print("\nTest metrics:")

for metric, value in test_metrics.items():

    print(f"{metric}: {value:.4f}")



# 14. CLASSIFICATION REPORT


report = classification_report(
    test_labels,
    test_predictions,
    labels=[0, 1, 2],
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_path = (
    OUTPUT_DIR / "test_classification_report.csv"
)

report_df.to_csv(report_path)



# 15. CONFUSION MATRIX


cm = confusion_matrix(
    test_labels,
    test_predictions,
    labels=[0, 1, 2]
)

cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

cm_path = OUTPUT_DIR / "test_confusion_matrix.csv"

cm_df.to_csv(cm_path)



# 16. SAVE TEST PREDICTIONS


prediction_records = []

model.eval()

with torch.no_grad():

    for batch in test_loader:

        images = batch["image"].to(DEVICE)
        labels = batch["label"].to(DEVICE).long()

        logits = model(images)

        probabilities = torch.softmax(logits, dim=1)

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        for i in range(len(labels)):

            record = {
                "image_id": batch["image_id"][i],
                "true_label": CLASS_NAMES[
                    labels[i].item()
                ],
                "predicted_label": CLASS_NAMES[
                    predictions[i].item()
                ],
            }

            for class_idx, class_name in enumerate(CLASS_NAMES):

                record[f"prob_{class_name}"] = float(
                    probabilities[i, class_idx].item()
                )

            prediction_records.append(record)


predictions_df = pd.DataFrame(prediction_records)

predictions_path = OUTPUT_DIR / "test_predictions.csv"

predictions_df.to_csv(
    predictions_path,
    index=False
)



# 17. SAVE FINAL SUMMARY


total_training_time = history_df[
    "epoch_time_seconds"
].sum()

summary = {
    "model": "ResNet18SAR",
    "pretrained": True,
    "input_channels": 1,
    "input_size": [512, 512],
    "total_parameters": int(total_params),
    "stage1_epochs": int(
        (history_df["stage"] == "Stage 1 - Frozen Backbone").sum()
    ),
    "stage2_epochs": int(
        (history_df["stage"] == "Stage 2 - Fine-tuning Layer4").sum()
    ),
    "best_checkpoint_stage": checkpoint["stage"],
    "best_checkpoint_epoch": int(checkpoint["epoch"]),
    "best_validation_macro_f1": float(
        checkpoint["val_macro_f1"]
    ),
    "best_validation_loss": float(
        checkpoint["val_loss"]
    ),
    "total_epoch_time_seconds": float(total_training_time),
    "test_metrics": test_metrics,
    "test_confusion_matrix": cm.tolist(),
}

summary_path = OUTPUT_DIR / "baseline_summary.json"

with open(summary_path, "w", encoding="utf-8") as f:

    json.dump(
        summary,
        f,
        indent=4
    )



# 18. FINAL OUTPUT


print("\n" + "=" * 60)
print("RESNET-18 TRAINING COMPLETED")
print("=" * 60)

print("\nFinal Test Results:")

for metric, value in test_metrics.items():

    print(f"{metric}: {value:.4f}")

print("\nConfusion Matrix:")
print(cm_df)

print("\nClassification Report:")
print(report_df)

print("\nGenerated files:")

print(f"1. Best model: {best_checkpoint_path}")
print(f"2. Training history: {history_path}")
print(f"3. Test predictions: {predictions_path}")
print(f"4. Confusion matrix: {cm_path}")
print(f"5. Classification report: {report_path}")
print(f"6. Summary: {summary_path}")

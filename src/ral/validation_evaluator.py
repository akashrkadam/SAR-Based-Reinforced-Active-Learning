
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

from src.ral.classifier_updater import (
    MANIFEST_PATH,
    FEATURE_ROOT,
    CLASS_NAMES,
)


OUTPUT_DIR = Path("outputs/ral/validation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class ValidationEvaluator:

    def __init__(self):

        print("Initializing Validation Evaluator...")

        
        # Load Validation embeddings
        

        self.metadata = pd.read_csv(
            FEATURE_ROOT / "validation_metadata.csv"
        )

        archive = np.load(
            FEATURE_ROOT / "validation_features.npz"
        )

        self.embeddings = archive["embeddings"].astype(
            np.float32
        )

        archive.close()

        if len(self.metadata) != len(self.embeddings):
            raise ValueError(
                "Validation metadata/embedding mismatch."
            )

        if self.metadata["image_id"].duplicated().any():
            raise ValueError(
                "Duplicate Validation image IDs."
            )

        self.image_ids = (
            self.metadata["image_id"].astype(str).tolist()
        )

        
        # Load labels separately from the manifest
        

        manifest = pd.read_csv(MANIFEST_PATH)

        id_column = (
            "image_id"
            if "image_id" in manifest.columns
            else "id"
        )

        validation_manifest = manifest[
            manifest["split"].astype(str).str.lower()
            == "validation"
        ].copy()

        validation_manifest[id_column] = (
            validation_manifest[id_column].astype(str)
        )

        if validation_manifest[id_column].duplicated().any():
            raise ValueError(
                "Duplicate Validation IDs in manifest."
            )

        label_map = validation_manifest.set_index(
            id_column
        )["class_label"].to_dict()

        if set(self.image_ids) != set(label_map):
            raise ValueError(
                "Validation feature IDs do not match "
                "Validation manifest IDs."
            )

        self.labels = np.asarray([
            label_map[image_id]
            for image_id in self.image_ids
        ])

        if not set(self.labels).issubset(CLASS_NAMES):
            raise ValueError(
                "Unexpected Validation class labels."
            )

        if set(self.labels) != set(CLASS_NAMES):
            raise ValueError(
                "Validation pool must contain all three classes."
            )
                
        # Stratified reward / monitoring split
        

        indices = np.arange(len(self.labels))

        self.reward_indices, self.monitor_indices = (
            train_test_split(
                indices,
                test_size=0.30,
                random_state=42,
                stratify=self.labels,
            )
        )

        print(
            "Reward evaluation samples:",
            len(self.reward_indices),
        )

        print(
            "Monitoring samples:",
            len(self.monitor_indices),
        )
        print("Validation samples:", len(self.image_ids))
        print("Embedding shape:", self.embeddings.shape)

        print(
            "Class distribution:",
            pd.Series(self.labels).value_counts().to_dict()
        )

    
    # Evaluate current fitted classifier
    

   
    def evaluate(self, updater, stage, subset="reward"):

        if not updater.is_fitted:
            raise RuntimeError(
                "Classifier must be fitted before evaluation."
            )

        
        # Leakage protection
        

        training_ids = set(updater.training_ids)
        validation_ids = set(self.image_ids)

        overlap = training_ids.intersection(validation_ids)

        if overlap:
            raise ValueError(
                f"Validation leakage detected: {len(overlap)} IDs."
            )

        
        # Select evaluation subset
        

        if subset == "reward":
            indices = self.reward_indices

        elif subset == "monitor":
            indices = self.monitor_indices

        else:
            raise ValueError(
                "subset must be 'reward' or 'monitor'."
            )

        evaluation_embeddings = self.embeddings[indices]
        evaluation_labels = self.labels[indices]

        evaluation_ids = [
            self.image_ids[index]
            for index in indices
        ]

        
        # Generate predictions
        

        probabilities = updater.classifier.predict_proba(
            evaluation_embeddings
        )

        classifier_classes = list(
            updater.classifier.named_steps["classifier"].classes_
        )

        probabilities = probabilities[
            :,
            [
                classifier_classes.index(name)
                for name in CLASS_NAMES
            ],
        ]

        predictions = np.asarray(CLASS_NAMES)[
            np.argmax(probabilities, axis=1)
        ]

        
        # Calculate metrics
        

        macro_f1 = f1_score(
            evaluation_labels,
            predictions,
            labels=CLASS_NAMES,
            average="macro",
            zero_division=0,
        )

        balanced_accuracy = balanced_accuracy_score(
            evaluation_labels,
            predictions,
        )

        accuracy = accuracy_score(
            evaluation_labels,
            predictions,
        )

        macro_precision = precision_score(
            evaluation_labels,
            predictions,
            labels=CLASS_NAMES,
            average="macro",
            zero_division=0,
        )

        macro_recall = recall_score(
            evaluation_labels,
            predictions,
            labels=CLASS_NAMES,
            average="macro",
            zero_division=0,
        )

        validation_loss = log_loss(
            evaluation_labels,
            probabilities,
            labels=CLASS_NAMES,
        )

        report = classification_report(
            evaluation_labels,
            predictions,
            labels=CLASS_NAMES,
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        )

        matrix = confusion_matrix(
            evaluation_labels,
            predictions,
            labels=CLASS_NAMES,
        )

        
        # Save stage-specific results
        

        safe_stage = (
            f"{stage}_{subset}".lower().replace(" ", "_")
        )

        report_df = pd.DataFrame(report).transpose()

        report_df.to_csv(
            OUTPUT_DIR / f"{safe_stage}_classification_report.csv"
        )

        pd.DataFrame(
            matrix,
            index=CLASS_NAMES,
            columns=CLASS_NAMES,
        ).to_csv(
            OUTPUT_DIR / f"{safe_stage}_confusion_matrix.csv"
        )

        predictions_df = pd.DataFrame({
            "image_id": evaluation_ids,
            "true_label": evaluation_labels,
            "predicted_label": predictions,
            "prob_Cargo": probabilities[:, 0],
            "prob_Fishing": probabilities[:, 1],
            "prob_Tanker": probabilities[:, 2],
        })

        predictions_df.to_csv(
            OUTPUT_DIR / f"{safe_stage}_predictions.csv",
            index=False,
        )

        results = {
            "stage": stage,
            "subset": subset,
            "evaluation_samples": len(evaluation_ids),
            "labeled_samples": len(updater.training_ids),
            "accuracy": float(accuracy),
            "macro_precision": float(macro_precision),
            "macro_recall": float(macro_recall),
            "macro_f1": float(macro_f1),
            "balanced_accuracy": float(balanced_accuracy),
            "log_loss": float(validation_loss),
            "class_f1": {
                class_name: float(report[class_name]["f1-score"])
                for class_name in CLASS_NAMES
            },
        }

        with open(
            OUTPUT_DIR / f"{safe_stage}_metrics.json",
            "w",
        ) as file:
            json.dump(results, file, indent=4)

        print("\n" + "=" * 60)
        print(f"VALIDATION RESULTS: {stage.upper()} ({subset.upper()})")
        print("=" * 60)

        for key, value in results.items():
            if isinstance(value, float):
                print(f"{key:22s}: {value:.4f}")
            else:
                print(f"{key:22s}: {value}")

        print("\nConfusion Matrix:")
        print(
            pd.DataFrame(
                matrix,
                index=CLASS_NAMES,
                columns=CLASS_NAMES,
            )
        )

        return results

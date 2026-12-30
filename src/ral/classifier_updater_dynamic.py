
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


MANIFEST_PATH = Path(
    "manifests/FUSAR_Ship_deduplicated_manifest.csv"
)

FEATURE_ROOT = Path("outputs/ral/features/resnet18")

CLASS_NAMES = ["Cargo", "Fishing", "Tanker"]


class LightweightClassifierUpdater:

    def __init__(self):
        print("Initializing lightweight classifier updater...")

        # --------------------------------------------------
        # Load feature metadata and embeddings
        # --------------------------------------------------

        self.seed_metadata = pd.read_csv(
            FEATURE_ROOT / "seed_metadata.csv"
        )

        self.agent_metadata = pd.read_csv(
            FEATURE_ROOT / "agent_metadata.csv"
        )

        seed_archive = np.load(
            FEATURE_ROOT / "seed_features.npz"
        )
        agent_archive = np.load(
            FEATURE_ROOT / "agent_features.npz"
        )

        self.seed_embeddings = seed_archive["embeddings"].astype(
            np.float32
        )

        self.agent_embeddings = agent_archive["embeddings"].astype(
            np.float32
        )

        seed_archive.close()
        agent_archive.close()

        # --------------------------------------------------
        # Validate feature alignment
        # --------------------------------------------------

        if len(self.seed_metadata) != len(self.seed_embeddings):
            raise ValueError("Seed metadata/embedding mismatch.")

        if len(self.agent_metadata) != len(self.agent_embeddings):
            raise ValueError("Agent metadata/embedding mismatch.")

        if self.seed_metadata["image_id"].duplicated().any():
            raise ValueError("Duplicate Seed image IDs.")

        if self.agent_metadata["image_id"].duplicated().any():
            raise ValueError("Duplicate Agent image IDs.")

        self.seed_ids = self.seed_metadata[
            "image_id"
        ].astype(str).tolist()

        self.agent_ids = self.agent_metadata[
            "image_id"
        ].astype(str).tolist()

        self.seed_embedding_by_id = {
            image_id: self.seed_embeddings[i]
            for i, image_id in enumerate(self.seed_ids)
        }

        self.agent_embedding_by_id = {
            image_id: self.agent_embeddings[i]
            for i, image_id in enumerate(self.agent_ids)
        }

        # --------------------------------------------------
        # Load Seed labels only
        # --------------------------------------------------

        manifest = pd.read_csv(MANIFEST_PATH)

        id_column = (
            "image_id"
            if "image_id" in manifest.columns
            else "id"
        )

        required_columns = {
            id_column,
            "split",
            "class_label",
        }

        if not required_columns.issubset(manifest.columns):
            raise ValueError(
                f"Manifest missing columns: "
                f"{required_columns - set(manifest.columns)}"
            )

        seed_manifest = manifest[
            manifest["split"].astype(str).str.lower() == "seed"
        ].copy()

        seed_manifest[id_column] = (
            seed_manifest[id_column].astype(str)
        )

        seed_labels = seed_manifest.set_index(
            id_column
        )["class_label"].to_dict()

        missing_labels = [
            image_id
            for image_id in self.seed_ids
            if image_id not in seed_labels
        ]

        if missing_labels:
            raise ValueError(
                f"Missing labels for {len(missing_labels)} Seed images."
            )

        self.training_ids = list(self.seed_ids)

        self.training_embeddings = np.stack([
            self.seed_embedding_by_id[image_id]
            for image_id in self.training_ids
        ])

        self.training_labels = np.array([
            seed_labels[image_id]
            for image_id in self.training_ids
        ])

        if not set(self.training_labels).issubset(CLASS_NAMES):
            raise ValueError("Unexpected Seed class label.")

        # --------------------------------------------------
        # Classifier
        # --------------------------------------------------

        self.classifier = Pipeline([
            (
                "scaler",
                StandardScaler()
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    C=1.0,
                    solver="lbfgs",
                    random_state=42,
                )
            ),
        ])

        self.is_fitted = False
        self.annotated_agent_ids = set()

        print("Seed samples:", len(self.training_ids))
        print("Seed embedding shape:", self.training_embeddings.shape)
        print("Agent candidates:", len(self.agent_ids))

    # ------------------------------------------------------
    # Train or retrain classifier on the complete labeled pool
    # ------------------------------------------------------

    def fit(self):

        unique_classes = set(self.training_labels)

        if unique_classes != set(CLASS_NAMES):
            raise ValueError(
                f"Expected all three classes. Found: {unique_classes}"
            )

        self.classifier.fit(
            self.training_embeddings,
            self.training_labels,
        )

        self.is_fitted = True

        train_predictions = self.classifier.predict(
            self.training_embeddings
        )

        train_accuracy = np.mean(
            train_predictions == self.training_labels
        )

        result = {
            "labeled_samples": len(self.training_ids),
            "training_accuracy": float(train_accuracy),
            "class_distribution": {
                class_name: int(
                    np.sum(self.training_labels == class_name)
                )
                for class_name in CLASS_NAMES
            },
        }

        return result

    # ------------------------------------------------------
    # Add newly annotated samples
    # ------------------------------------------------------

    def update(self, annotations):

        if annotations is None or annotations.empty:
            raise ValueError("No annotations supplied.")

        required = {"image_id", "label"}

        if not required.issubset(annotations.columns):
            raise ValueError(
                f"Annotations must contain {required}."
            )

        annotations = annotations.copy()

        annotations["image_id"] = (
            annotations["image_id"].astype(str)
        )

        if annotations["image_id"].duplicated().any():
            raise ValueError("Duplicate annotation IDs.")

        new_embeddings = []
        new_labels = []
        new_ids = []

        for _, row in annotations.iterrows():

            image_id = row["image_id"]
            label = row["label"]

            if image_id not in self.agent_embedding_by_id:
                raise ValueError(
                    f"Unknown Agent image: {image_id}"
                )

            if image_id in self.annotated_agent_ids:
                raise ValueError(
                    f"Image already annotated: {image_id}"
                )

            if label not in CLASS_NAMES:
                raise ValueError(
                    f"Invalid class label: {label}"
                )

            new_embeddings.append(
                self.agent_embedding_by_id[image_id]
            )

            new_labels.append(label)
            new_ids.append(image_id)

        # Append only after all annotations pass validation
        self.training_embeddings = np.concatenate(
            [
                self.training_embeddings,
                np.stack(new_embeddings),
            ],
            axis=0,
        )

        self.training_labels = np.concatenate(
            [
                self.training_labels,
                np.asarray(new_labels),
            ]
        )

        self.training_ids.extend(new_ids)

        self.annotated_agent_ids.update(new_ids)

        return self.fit()

    # ------------------------------------------------------
    # Predict remaining Agent candidates
    # ------------------------------------------------------

    def predict(self, image_ids):

        if not self.is_fitted:
            raise RuntimeError(
                "Classifier must be fitted before prediction."
            )

        image_ids = [str(x) for x in image_ids]

        unknown_ids = [
            image_id
            for image_id in image_ids
            if image_id not in self.agent_embedding_by_id
        ]

        if unknown_ids:
            raise ValueError(
                f"Unknown Agent IDs: {unknown_ids[:5]}"
            )

        if set(image_ids) & self.annotated_agent_ids:
            raise ValueError(
                "Cannot predict on already annotated Agent samples."
            )

        if not image_ids:
            return pd.DataFrame(
                columns=[
                    "image_id",
                    "predicted_class",
                    "prob_Cargo",
                    "prob_Fishing",
                    "prob_Tanker",
                    "prediction_entropy",
                ]
            )

        embeddings = np.stack([
            self.agent_embedding_by_id[image_id]
            for image_id in image_ids
        ])

        probabilities = self.classifier.predict_proba(
            embeddings
        )

        classifier_classes = list(
            self.classifier.named_steps["classifier"].classes_
        )

        # Explicitly arrange probabilities in Cargo/Fishing/Tanker order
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

        entropy = -np.sum(
            probabilities * np.log(
                np.clip(probabilities, 1e-12, 1.0)
            ),
            axis=1,
        )

        result = pd.DataFrame({
            "image_id": image_ids,
            "predicted_class": predictions,
            "prob_Cargo": probabilities[:, 0],
            "prob_Fishing": probabilities[:, 1],
            "prob_Tanker": probabilities[:, 2],
            "prediction_entropy": entropy,
        })

        probability_columns = [
            "prob_Cargo",
            "prob_Fishing",
            "prob_Tanker",
        ]
        result_probabilities = result[probability_columns].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(result_probabilities).all():
            raise RuntimeError("Classifier produced non-finite probabilities.")

        if not np.allclose(
            result_probabilities.sum(axis=1), 1.0, atol=1e-5
        ):
            raise RuntimeError(
                "Classifier probabilities do not sum to one."
            )

        if not np.isfinite(result["prediction_entropy"]).all():
            raise RuntimeError("Classifier produced non-finite entropy.")

        return result


from pathlib import Path

import numpy as np
import pandas as pd

from src.ral.oracle import SimulatedAnnotationOracle
from src.ral.batch_selector import (
    select_batch,
    remove_selected_candidates,
)



# CONFIGURATION


MANIFEST_PATH = Path(
    "manifests/FUSAR_Ship_deduplicated_manifest.csv"
)

STATE_DIR = Path("outputs/ral/states")

METADATA_PATH = STATE_DIR / "candidate_state_metadata.csv"
STATE_PATH = STATE_DIR / "candidate_states_normalized.npy"

DEFAULT_BATCH_SIZE = 16
DEFAULT_ACQUISITION_BUDGET = 80



# ACQUISITION ENVIRONMENT


class RALAcquisitionEnvironment:

    def __init__(
        self,
        batch_size=DEFAULT_BATCH_SIZE,
        acquisition_budget=DEFAULT_ACQUISITION_BUDGET,
    ):

        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if acquisition_budget <= 0:
            raise ValueError("Acquisition budget must be positive.")

        self.batch_size = int(batch_size)
        self.acquisition_budget = int(acquisition_budget)

        self.oracle = SimulatedAnnotationOracle(
            manifest_path=MANIFEST_PATH
        )

        # ----------------------------------------------------
        # Load manifest for the initial labeled Seed pool.
        # ----------------------------------------------------

        if not MANIFEST_PATH.exists():
            raise FileNotFoundError(MANIFEST_PATH)

        manifest = pd.read_csv(
            MANIFEST_PATH,
            dtype={"mmsi": str}
        )

        id_column = (
            "image_id" if "image_id" in manifest.columns
            else "id"
        )

        required = {
            id_column,
            "mmsi",
            "split",
            "class_label",
        }

        missing = required - set(manifest.columns)

        if missing:
            raise ValueError(
                f"Manifest missing columns: {missing}"
            )

        manifest = manifest.rename(
            columns={id_column: "image_id"}
        )

        manifest["image_id"] = manifest["image_id"].astype(str)
        manifest["mmsi"] = manifest["mmsi"].astype(str)

        seed = manifest[
            manifest["split"].astype(str).str.lower() == "seed"
        ].copy()

        if seed.empty:
            raise ValueError("Seed pool is empty.")

        self.labeled_pool = seed[
            ["image_id", "mmsi", "class_label"]
        ].rename(
            columns={"class_label": "label"}
        ).reset_index(drop=True)

        # ----------------------------------------------------
        # Load Agent candidate metadata and initial states.
        # ----------------------------------------------------

        if not METADATA_PATH.exists():
            raise FileNotFoundError(METADATA_PATH)

        if not STATE_PATH.exists():
            raise FileNotFoundError(STATE_PATH)

        self.candidates = pd.read_csv(
            METADATA_PATH,
            dtype={"mmsi": str}
        )

        self.candidates["image_id"] = (
            self.candidates["image_id"].astype(str)
        )

        self.candidates["mmsi"] = (
            self.candidates["mmsi"].astype(str)
        )

        self.base_states = np.load(STATE_PATH).astype(
            np.float32
        )

        if self.base_states.shape != (
            len(self.candidates), 7
        ):
            raise ValueError(
                "Candidate metadata and state matrix dimensions "
                "do not match."
            )

        if self.candidates["image_id"].duplicated().any():
            raise ValueError("Duplicate Agent candidate IDs.")

        if not all(
            self.oracle.contains(image_id)
            for image_id in self.candidates["image_id"]
        ):
            raise ValueError(
                "State candidates contain IDs outside the oracle Agent pool."
            )

        
        # Candidate rows and their static state rows remain aligned.
        self._state_by_id = {
            image_id: self.base_states[index].copy()
            for index, image_id in enumerate(
                self.candidates["image_id"]
            )
        }
        if set(self.candidates["image_id"]) != self._state_by_id.keys():
                    raise ValueError("Candidate state mapping is inconsistent.")
        

        # ----------------------------------------------------
        # Episode history
        # ----------------------------------------------------

        self.selected_image_ids = []
        self.selected_mmsi_history = []

        self.round_index = 0
        self.selected_count = 0
        self.done = False
        self.prediction_refresh_count = 0

        if self.acquisition_budget > len(self.candidates):
            raise ValueError(
                "Acquisition budget exceeds Agent pool size."
            )

        print("\nRAL acquisition environment initialized.")
        print("Initial labeled Seed pool:", len(self.labeled_pool))
        print("Initial Agent candidates:", len(self.candidates))
        print("Batch size:", self.batch_size)
        print("Acquisition budget:", self.acquisition_budget)

    
    # BUILD CURRENT OBSERVATION
    

    def get_observation(self):

        candidate_ids = self.candidates["image_id"].tolist()

        if candidate_ids:
            states = np.stack([
                self._state_by_id[image_id]
                for image_id in candidate_ids
            ]).astype(np.float32)
        else:
            states = np.empty((0, 7), dtype=np.float32)
        # Update dynamic vessel-history feature.
        selected_counts = {}

        for mmsi in self.selected_mmsi_history:
            selected_counts[mmsi] = (
                selected_counts.get(mmsi, 0) + 1
            )

        for index, mmsi in enumerate(self.candidates["mmsi"]):

            states[index, 6] = min(
                selected_counts.get(str(mmsi), 0),
                3
            ) / 3.0

        context = {
            "round_index": self.round_index,
            "selected_count": self.selected_count,
            "total_budget": self.acquisition_budget,
            "remaining_budget": (
                self.acquisition_budget - self.selected_count
            ),
            "budget_fraction_used": (
                self.selected_count / self.acquisition_budget
            ),
            "remaining_candidates": len(self.candidates),
        }

        return {
            "image_ids": candidate_ids,
            "mmsi": self.candidates["mmsi"].tolist(),
            "states": states,
            "episode_context": context,
        }


    
    # REFRESH DYNAMIC CLASSIFIER FEATURES
    

    def update_candidate_predictions(self, predictions):
        """
        Refresh probability and uncertainty state features using the
        latest lightweight classifier predictions.

        Expected columns:
            image_id, predicted_class, prob_Cargo, prob_Fishing,
            prob_Tanker, prediction_entropy

        State columns 0-3 are dynamic classifier features.
        Columns 4-5 (diversity) remain unchanged.
        Column 6 (vessel history) is rebuilt by get_observation().
        No ground-truth candidate labels are accepted or accessed here.
        """

        if self.done:
            raise RuntimeError(
                "Cannot update predictions after the episode has finished."
            )

        if predictions is None or predictions.empty:
            raise ValueError("No candidate predictions supplied.")

        required = {
            "image_id",
            "predicted_class",
            "prob_Cargo",
            "prob_Fishing",
            "prob_Tanker",
            "prediction_entropy",
        }

        missing = required - set(predictions.columns)
        if missing:
            raise ValueError(
                f"Prediction DataFrame missing columns: {missing}"
            )

        predictions = predictions.copy()
        predictions["image_id"] = predictions["image_id"].astype(str)

        if predictions["image_id"].duplicated().any():
            raise ValueError("Duplicate IDs in candidate predictions.")

        current_ids = self.candidates["image_id"].astype(str).tolist()
        predicted_ids = predictions["image_id"].tolist()

        if set(predicted_ids) != set(current_ids):
            missing_ids = set(current_ids) - set(predicted_ids)
            extra_ids = set(predicted_ids) - set(current_ids)
            raise ValueError(
                "Predictions must cover exactly the remaining candidates. "
                f"Missing={len(missing_ids)}, extra={len(extra_ids)}."
            )

        probability_columns = [
            "prob_Cargo",
            "prob_Fishing",
            "prob_Tanker",
        ]

        probabilities = predictions[probability_columns].to_numpy(
            dtype=np.float64
        )
        entropy = predictions["prediction_entropy"].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(probabilities).all():
            raise ValueError("Candidate probabilities contain NaN or Inf.")

        if not np.isfinite(entropy).all():
            raise ValueError("Candidate entropy contains NaN or Inf.")

        if ((probabilities < 0.0) | (probabilities > 1.0)).any():
            raise ValueError("Candidate probabilities must be in [0, 1].")

        probability_sums = probabilities.sum(axis=1)
        if not np.allclose(probability_sums, 1.0, atol=1e-5):
            raise ValueError(
                "Candidate probability rows must sum to 1."
            )

        max_entropy = float(np.log(3.0))
        if ((entropy < -1e-8) | (entropy > max_entropy + 1e-5)).any():
            raise ValueError(
                "Prediction entropy is outside the valid three-class range."
            )

        class_names = np.asarray(["Cargo", "Fishing", "Tanker"])
        expected_classes = class_names[np.argmax(probabilities, axis=1)]
        supplied_classes = predictions["predicted_class"].astype(str).to_numpy()

        if not np.array_equal(expected_classes, supplied_classes):
            raise ValueError(
                "predicted_class does not match the maximum-probability class."
            )

        # Index predictions by ID so candidate order is never assumed.
        prediction_by_id = predictions.set_index("image_id")

        for image_id in current_ids:
            row = prediction_by_id.loc[image_id]

            # Dynamic state features: class probabilities + entropy.
            self._state_by_id[image_id][0:3] = row[
                probability_columns
            ].to_numpy(dtype=np.float32)

            self._state_by_id[image_id][3] = np.float32(
                row["prediction_entropy"]/ max_entropy
            )

        # Keep metadata synchronized for diagnostics and downstream code.
        prediction_columns = [
            "predicted_class",
            "prob_Cargo",
            "prob_Fishing",
            "prob_Tanker",
            "prediction_entropy",
        ]

        indexed = predictions.set_index("image_id")
        for column in prediction_columns:
            self.candidates[column] = self.candidates["image_id"].map(
                indexed[column]
            )

        self.prediction_refresh_count = getattr(
            self, "prediction_refresh_count", 0
        ) + 1

        return {
            "updated_candidates": len(current_ids),
            "prediction_refresh_count": self.prediction_refresh_count,
            "mean_entropy": float(entropy.mean()),
        }

    
    # EXECUTE ONE ACQUISITION STEP
    

    
    
    # EXECUTE ONE ACQUISITION STEP
    

    def step(self, scores):
        """
        Legacy score-based selection.

        Retained for compatibility with existing environment tests.
        PPO should use step_selected() instead.
        """

        if self.done:
            raise RuntimeError(
                "Episode has finished. Start a new environment."
            )

        if len(self.candidates) == 0:
            raise RuntimeError("No remaining candidates.")

        scores = np.asarray(scores, dtype=np.float64)

        if scores.ndim != 1 or len(scores) != len(self.candidates):
            raise ValueError(
                "One acquisition score is required per candidate."
            )

        if not np.isfinite(scores).all():
            raise ValueError(
                "Acquisition scores contain NaN or Inf."
            )

        remaining_budget = (
            self.acquisition_budget - self.selected_count
        )

        current_batch_size = min(
            self.batch_size,
            remaining_budget
        )

        selected = select_batch(
            candidates=self.candidates,
            scores=scores,
            batch_size=current_batch_size,
        )

        selected_ids = selected["image_id"].tolist()

        return self._execute_selected(selected_ids)


    
    # PPO-BASED EXACT BATCH EXECUTION
    

    def step_selected(self, selected_image_ids):
        """
        Execute the exact candidate IDs selected by the PPO agent.

        The environment does not rank or reselect candidates here.
        It validates the supplied action and passes it to the oracle.
        """

        if self.done:
            raise RuntimeError(
                "Episode has finished. Start a new environment."
            )

        if len(self.candidates) == 0:
            raise RuntimeError("No remaining candidates.")

        if selected_image_ids is None:
            raise ValueError("Selected image IDs cannot be None.")

        selected_image_ids = list(selected_image_ids)

        if not selected_image_ids:
            raise ValueError("Selected batch cannot be empty.")

        # ----------------------------------------------------
        # 1. Validate selected IDs
        # ----------------------------------------------------

        if len(selected_image_ids) != len(set(selected_image_ids)):
            raise ValueError(
                "Selected batch contains duplicate image IDs."
            )

        current_ids = set(
            self.candidates["image_id"].astype(str)
        )

        selected_image_ids = [
            str(image_id) for image_id in selected_image_ids
        ]

        if len(selected_image_ids) != len(set(selected_image_ids)):
            raise ValueError(
                "Selected batch contains duplicate image IDs."
            )

        unavailable_ids = (
            set(selected_image_ids) - current_ids
        )

        if unavailable_ids:
            raise ValueError(
                "Selected IDs must belong to the current candidate pool. "
                f"Invalid IDs: {list(unavailable_ids)[:5]}"
            )

        # ----------------------------------------------------
        # 2. Validate batch size against remaining budget
        # ----------------------------------------------------

        remaining_budget = (
            self.acquisition_budget - self.selected_count
        )

        expected_batch_size = min(
            self.batch_size,
            remaining_budget
        )

        if len(selected_image_ids) != expected_batch_size:
            raise ValueError(
                f"Expected {expected_batch_size} selected candidates, "
                f"received {len(selected_image_ids)}."
            )

        # ----------------------------------------------------
        # 3. Validate vessel-level constraint
        # ----------------------------------------------------

        selected = (
            self.candidates
            .set_index("image_id")
            .loc[selected_image_ids]
            .reset_index()
        )

        selected_mmsi = selected["mmsi"].astype(str)

        if selected_mmsi.duplicated().any():
            raise ValueError(
                "PPO selected multiple images from the same MMSI."
            )

        # Execute the exact PPO-selected batch.
        return self._execute_selected(selected_image_ids)


    
    # SHARED SELECTION EXECUTION
    

    def _execute_selected(self, selected_image_ids):
        """
        Shared execution logic for score-based and PPO-based actions.

        This method:
        1. Validates the selected batch.
        2. Reveals labels through the simulated oracle.
        3. Updates the labeled pool and episode history.
        4. Removes acquired candidates.
        5. Returns the next observation and annotations.
        """

        if self.done:
            raise RuntimeError(
                "Episode has finished. Start a new environment."
            )

        selected_image_ids = [
            str(image_id) for image_id in selected_image_ids
        ]

        if not selected_image_ids:
            raise ValueError("Selected batch cannot be empty.")

        if len(selected_image_ids) != len(set(selected_image_ids)):
            raise ValueError("Duplicate selected image IDs.")

        # Retrieve rows in the exact action order.
        candidate_indexed = self.candidates.set_index(
            "image_id",
            drop=False
        )

        try:
            selected = candidate_indexed.loc[
                selected_image_ids
            ].reset_index(drop=True)

        except KeyError as exc:
            raise ValueError(
                "Selected candidates are not all in the current pool."
            ) from exc

        if selected["mmsi"].astype(str).duplicated().any():
            raise ValueError(
                "Selected batch violates the one-image-per-MMSI constraint."
            )

        # ----------------------------------------------------
        # 1. Reveal labels only after action validation
        # ----------------------------------------------------

        annotations = self.oracle.reveal(selected_image_ids)

        # ----------------------------------------------------
        # 2. Update labeled pool
        # ----------------------------------------------------

        selected_records = selected[
            ["image_id", "mmsi"]
        ].merge(
            annotations,
            on="image_id",
            how="inner",
            validate="one_to_one",
        )

        if len(selected_records) != len(selected):
            raise RuntimeError(
                "Annotation count does not match selected batch."
            )

        self.labeled_pool = pd.concat(
            [
                self.labeled_pool,
                selected_records[
                    ["image_id", "mmsi", "label"]
                ],
            ],
            ignore_index=True,
        )

        # ----------------------------------------------------
        # 3. Update selection history
        # ----------------------------------------------------

        selected_mmsi = (
            selected["mmsi"].astype(str).tolist()
        )

        self.selected_image_ids.extend(selected_image_ids)
        self.selected_mmsi_history.extend(selected_mmsi)

        self.selected_count += len(selected)
        self.round_index += 1

        # ----------------------------------------------------
        # 4. Remove selected candidates
        # ----------------------------------------------------

        self.candidates = remove_selected_candidates(
            self.candidates,
            selected_image_ids,
        )

        # ----------------------------------------------------
        # 5. Check episode completion
        # ----------------------------------------------------

        self.done = (
            self.selected_count >= self.acquisition_budget
            or len(self.candidates) == 0
        )

        # ----------------------------------------------------
        # 6. Construct next observation
        # ----------------------------------------------------

        next_observation = self.get_observation()

        # ----------------------------------------------------
        # 7. Return execution information
        # ----------------------------------------------------

        info = {
            "round": self.round_index,
            "selected_count": len(selected),
            "total_selected": self.selected_count,
            "labeled_pool_size": len(self.labeled_pool),
            "remaining_candidates": len(self.candidates),
            "remaining_budget": (
                self.acquisition_budget - self.selected_count
            ),
            "done": self.done,
            "selected_image_ids": selected_image_ids,
            "selected_mmsi": selected_mmsi,
        }

        # Reward will be calculated after classifier update
        # and validation evaluation.
        reward = None

        return next_observation, annotations, reward, info

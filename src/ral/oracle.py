
from pathlib import Path

import pandas as pd


class SimulatedAnnotationOracle:
    """
    Simulated annotation oracle for the Agent pool.

    Labels are revealed only for explicitly selected image IDs.
    """

    def __init__(
        self,
        manifest_path="manifests/FUSAR_Ship_deduplicated_manifest.csv",
    ):
        self.manifest_path = Path(manifest_path)

        if not self.manifest_path.exists():
            raise FileNotFoundError(self.manifest_path)

        manifest = pd.read_csv(
            self.manifest_path,
            dtype={"mmsi": str}
        )

        # Support both manifest identifier conventions.
        if "image_id" in manifest.columns:
            id_column = "image_id"
        elif "id" in manifest.columns:
            id_column = "id"
        else:
            raise ValueError(
                "Manifest must contain either 'image_id' or 'id'. "
                f"Available columns: {list(manifest.columns)}"
            )

        required = {"mmsi", "split", "class_label"}
        missing = required - set(manifest.columns)

        if missing:
            raise ValueError(
                f"Manifest missing required columns: {missing}"
            )

        manifest = manifest.rename(
            columns={id_column: "image_id"}
        )

        if manifest["image_id"].duplicated().any():
            raise ValueError("Duplicate image IDs in manifest.")

        agent = manifest[
            manifest["split"].astype(str).str.lower() == "agent"
        ].copy()

        if agent.empty:
            raise ValueError("No Agent records found.")

        if agent["image_id"].isna().any():
            raise ValueError("Missing Agent image IDs.")

        if agent["class_label"].isna().any():
            raise ValueError("Missing Agent labels.")

        if agent["mmsi"].isna().any():
            raise ValueError("Missing Agent MMSI values.")

        agent["image_id"] = agent["image_id"].astype(str)

        self._agent_ids = set(agent["image_id"])

        # Private ground-truth storage.
        self.__labels = dict(
            zip(
                agent["image_id"],
                agent["class_label"].astype(str)
            )
        )

        self._revealed_ids = set()

        print("Simulated annotation oracle initialized.")
        print("Manifest ID column:", id_column)
        print("Agent candidates:", len(self._agent_ids))
        print("Internal labels:", len(self.__labels))
    def contains(self, image_id):
        """Check whether an image belongs to the Agent pool."""
        return str(image_id) in self._agent_ids
    @property
    def total_candidates(self):
        return len(self._agent_ids)

    @property
    def revealed_count(self):
        return len(self._revealed_ids)

    @property
    def remaining_count(self):
        return self.total_candidates - self.revealed_count

    def reveal(self, selected_image_ids):

        selected_ids = [str(x) for x in selected_image_ids]

        if not selected_ids:
            raise ValueError("No image IDs supplied.")

        if len(selected_ids) != len(set(selected_ids)):
            raise ValueError("Duplicate IDs in annotation request.")

        unknown = set(selected_ids) - self._agent_ids

        if unknown:
            raise ValueError(
                f"IDs outside Agent pool: {sorted(unknown)[:5]}"
            )

        already_revealed = set(selected_ids) & self._revealed_ids

        if already_revealed:
            raise ValueError(
                "Already annotated: "
                f"{sorted(already_revealed)[:5]}"
            )

        annotations = pd.DataFrame({
            "image_id": selected_ids,
            "label": [
                self.__labels[x] for x in selected_ids
            ]
        })

        self._revealed_ids.update(selected_ids)

        return annotations

    def is_revealed(self, image_id):
        return str(image_id) in self._revealed_ids

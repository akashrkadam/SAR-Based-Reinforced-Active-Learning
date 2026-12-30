
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
from torch.utils.data import Dataset

from .transforms import pad_to_square, SARTrainAugmentation


CLASS_TO_IDX = {
    "Cargo": 0,
    "Fishing": 1,
    "Tanker": 2,
}


class FUSARShipDataset(Dataset):

    def __init__(
        self,
        manifest_path,
        image_root,
        split,
        augment=False,
        image_size=512
    ):
        self.manifest = pd.read_csv(manifest_path)
        self.image_root = Path(image_root)
        self.split = split
        self.image_size = image_size

        self.manifest = self.manifest[
            self.manifest["split"].str.lower() == split.lower()
        ].reset_index(drop=True)

        if self.manifest.empty:
            raise ValueError(f"No records found for split: {split}")

        self.augment = SARTrainAugmentation() if augment else None

    def __len__(self):
        return len(self.manifest)

        
    def _resolve_image_path(self, row):
        relative_path = Path(str(row["path"]))
        image_id = str(row["id"])

        extensions = [".tiff", ".tif", ".TIFF", ".TIF"]

        candidates = []

        # Case 1: Manifest path contains the directory.
        for ext in extensions:
            candidates.append(
                self.image_root / relative_path / f"{image_id}{ext}"
            )

        # Case 2: Image is directly inside the image root.
        for ext in extensions:
            candidates.append(
                self.image_root / f"{image_id}{ext}"
            )

        # Case 3: Manifest path already contains the filename.
        candidates.append(self.image_root / relative_path)

        for candidate in candidates:
            if candidate.is_file():
                return candidate

        raise FileNotFoundError(
            f"Image not found for ID: {image_id}\n"
            f"Manifest path: {relative_path}\n"
            f"Checked locations:\n" +
            "\n".join(str(p) for p in candidates)
        )


    def __getitem__(self, index):
        row = self.manifest.iloc[index]

        image_path = self._resolve_image_path(row)

        image = tifffile.imread(image_path)

        if image.ndim != 2:
            raise ValueError(
                f"Expected grayscale image, got shape {image.shape}: "
                f"{image_path}"
            )

        if image.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 image, got {image.dtype}: {image_path}"
            )

        # Convert [H, W] into [1, H, W].
        image = torch.from_numpy(image.copy()).unsqueeze(0)

        # Convert uint8 [0, 255] to float32 [0, 1].
        image = image.float() / 255.0

        image, padding_info = pad_to_square(
            image,
            size=self.image_size
        )

        if self.augment is not None:
            image = self.augment(image)

        label_name = row["class_label"]
        label = CLASS_TO_IDX[label_name]

        return {
            "image": image,
            "label": torch.tensor(label, dtype=torch.long),
            "image_id": str(row["id"]),
            "mmsi": str(row["mmsi_normalized"]),
            "padding": padding_info,
        }


import torch
import torch.nn.functional as F


def pad_to_square(image: torch.Tensor, size: int = 512):
    """
    Input:  [1, H, W]
    Output: [1, size, size]

    Uses symmetric zero-padding. Does not resize the image.
    """
    _, height, width = image.shape

    if height > size or width > size:
        raise ValueError(
            f"Image dimensions {(height, width)} exceed target size {size}"
        )

    pad_h = size - height
    pad_w = size - width

    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    padded = F.pad(
        image,
        (left, right, top, bottom),
        mode="constant",
        value=0
    )

    padding_info = {
        "original_height": height,
        "original_width": width,
        "pad_top": top,
        "pad_bottom": bottom,
        "pad_left": left,
        "pad_right": right,
    }

    return padded, padding_info


class SARTrainAugmentation:
    """Apply simple geometric augmentations to training images only."""

    def __call__(self, image: torch.Tensor):
        if torch.rand(()) < 0.5:
            image = torch.flip(image, dims=[2])  # Horizontal flip

        if torch.rand(()) < 0.5:
            image = torch.flip(image, dims=[1])  # Vertical flip

        # Random rotation by 0, 90, 180, or 270 degrees
        k = torch.randint(0, 4, (1,)).item()
        image = torch.rot90(image, k=k, dims=[1, 2])

        return image

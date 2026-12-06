"""C2: mass regressor (owner: P1, Shiv).

Takes a top-down meal photo and estimates the total mass of food on the plate, in grams.
C3 splits that total across the items C1 found: grams_i = total_mass * area_fraction_i.

The model is a ResNet-18 (ImageNet init) with a single-output regression head, fine-tuned
on Nutrition5k overhead photos (see notebooks/c2_mass_regressor.ipynb for training).
Validation mass error: 43.1 g on average, vs 121.1 g for always guessing the median.
It tends to underestimate heavy plates (bowls, piled-up food) since a top-down photo
can't show how tall the food is.

Example:
    from plate_check.c2_mass import MassRegressor

    regressor = MassRegressor()              # load once, e.g. at server startup
    grams = regressor.predict("plate.png")   # -> 412.7

predict() accepts a file path, raw image bytes (e.g. a decoded upload), a file-like object
(e.g. a Streamlit UploadedFile), a PIL image, or an H x W x 3 uint8 numpy array.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image

# The trained weights are not in git (too big). Download c2_best.pt from the team's
# GitHub release / Drive folder and put it here, or pass a different path.
DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parents[2] / "models" / "c2_best.pt"

INPUT_SIZE = 224  # the proposal's C2 input: 3 x 224 x 224

# Same normalization the model was trained with (standard ImageNet stats).
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def build_model() -> nn.Module:
    """ResNet-18 with its 1000-class layer swapped for a single output (mass)."""
    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def open_image(image) -> Image.Image:
    """Turn any of the supported input types into an RGB PIL image."""
    if isinstance(image, Image.Image):
        pil_image = image
    elif isinstance(image, np.ndarray):
        pil_image = Image.fromarray(image)
    elif isinstance(image, (bytes, bytearray)):
        pil_image = Image.open(io.BytesIO(image))
    elif isinstance(image, (str, Path)) or hasattr(image, "read"):
        pil_image = Image.open(image)
    else:
        raise TypeError(f"Can't read an image from {type(image).__name__}")
    return pil_image.convert("RGB")


def preprocess(image) -> torch.Tensor:
    """Pad the photo to a square, resize to 224 x 224, and normalize.

    This must match training exactly. Padding (instead of cropping) matters: cropping
    could cut food off the edge of the plate, and the model reads apparent size as mass.
    """
    pil_image = open_image(image)
    width, height = pil_image.size
    side = max(width, height)

    square = Image.new("RGB", (side, side))  # black padding, same as training
    square.paste(pil_image, ((side - width) // 2, (side - height) // 2))
    square = square.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)

    pixels = torch.from_numpy(np.array(square)).permute(2, 0, 1).float() / 255.0
    return (pixels - IMAGENET_MEAN) / IMAGENET_STD


class MassRegressor:
    """Loads the trained C2 checkpoint and predicts total food mass in grams."""

    def __init__(self, weights_path: str | Path = DEFAULT_WEIGHTS_PATH, device: str | None = None):
        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"C2 weights not found at {weights_path}. Download c2_best.pt and put it "
                "in the repo's models/ folder (it isn't committed to git)."
            )

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        checkpoint = torch.load(weights_path, map_location=self.device)
        self.model = build_model()
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(self.device)
        self.model.eval()

        # The model was trained to predict a standardized mass, (grams - mean) / std,
        # so we need the training mean and std to convert its output back to grams.
        self.train_mean_grams = float(checkpoint["MU"])
        self.train_std_grams = float(checkpoint["SD"])

    @torch.no_grad()
    def predict(self, image) -> float:
        """Return the estimated total food mass on the plate, in grams."""
        batch = preprocess(image).unsqueeze(0).to(self.device)
        standardized_mass = self.model(batch).item()
        grams = standardized_mass * self.train_std_grams + self.train_mean_grams
        return max(grams, 0.0)  # a plate can't weigh less than nothing


if __name__ == "__main__":
    # Quick manual check: python -m plate_check.c2_mass path/to/photo.png
    import sys

    if len(sys.argv) < 2:
        sys.exit("usage: python -m plate_check.c2_mass PHOTO [WEIGHTS]")
    weights = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_WEIGHTS_PATH
    regressor = MassRegressor(weights)
    print(f"Estimated food mass: {regressor.predict(sys.argv[1]):.0f} g")

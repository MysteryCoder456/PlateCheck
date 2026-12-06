"""C2: team-trained total-mass regressor (owner: P1).

Takes a top-down meal photo and predicts the total food mass on the plate, in grams.
C3 splits that total across the items C1 found (grams_i = total_mass * area_i).

The weights are a ResNet-18 (ImageNet init) with a 1-unit linear head, fine-tuned on
Nutrition5k overhead RGB shots (see notebooks/C2_mass_regressor.ipynb). The head predicts
a standardized mass z = (grams - MU) / SD; MU and SD are stored in the checkpoint.
Preprocessing here must stay identical to the notebook's `eval_tf` / `load_square`.
"""

from __future__ import annotations

import gc
import io
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Self

import numpy as np
import torch
import torchvision
from PIL import Image
from torch import nn

# The best-epoch checkpoint from the notebook, stored in Git LFS next to this file.
DEFAULT_CHECKPOINT = Path(str(resources.files(__package__).joinpath("c2_best.pt")))

INPUT_SIZE = 224  # the proposal's C2 input: 3 x 224 x 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ImageInput = Image.Image | bytes | str | Path | np.ndarray


@dataclass(frozen=True)
class MassResult:
    """Output of C2 for one photo."""

    grams: float  # predicted total food mass, clamped at 0
    z: float  # raw standardized model output, (grams - MU) / SD before clamping

    @property
    def kilograms(self) -> float:
        return self.grams / 1000.0


def build_model() -> nn.Module:
    """The C2 architecture: ResNet-18 with its classifier swapped for a 1-unit head.

    No ImageNet download: the checkpoint overwrites every weight anyway.
    """
    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class FoodMassRegressor:
    """Frozen C2 mass regressor.

    >>> reg = FoodMassRegressor()  # packaged c2_best.pt
    >>> reg.predict(Image.open("rgb.png")).grams

    Holds a model on the chosen device until `close()` is called. Use it as a
    context manager to release the model (and any GPU memory) automatically:

    >>> with FoodMassRegressor(device="cpu") as reg:
    ...     grams = reg.predict(png_bytes).grams
    """

    def __init__(
        self,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        device: str | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.device = torch.device(device or default_device())

        ck = _load_checkpoint(self.checkpoint)
        self.mu = float(ck["MU"])
        self.sd = float(ck["SD"])
        self.epoch: int | None = ck.get("epoch")
        self.input_size = int(ck.get("cfg", {}).get("IMG", INPUT_SIZE))

        model = build_model()
        model.load_state_dict(ck["model"])
        model.requires_grad_(False)
        self._model: nn.Module | None = model.to(self.device).eval()

        self._mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    # ------------------------------------------------------------------ lifecycle

    @property
    def model(self) -> nn.Module:
        if self._model is None:
            raise RuntimeError("FoodMassRegressor has been closed")
        return self._model

    @property
    def closed(self) -> bool:
        return self._model is None

    def close(self) -> None:
        """Drop the model and free its device memory. Safe to call more than once."""
        if self._model is None:
            return
        self._model = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self.closed else f"device={self.device.type}"
        return f"FoodMassRegressor({self.checkpoint.name}, epoch={self.epoch}, {state})"

    # ------------------------------------------------------------------ inference

    def predict(self, image: ImageInput) -> MassResult:
        """Predict the total mass of the food in one photo."""
        return self.predict_batch([image])[0]

    @torch.no_grad()
    def predict_batch(self, images: Sequence[ImageInput]) -> list[MassResult]:
        """Predict several photos in one forward pass."""
        if not images:
            return []
        x = torch.stack([self.preprocess(im) for im in images]).to(self.device)
        x = (x.float() / 255.0 - self._mean) / self._std
        z = self.model(x).squeeze(1).float().cpu().tolist()
        return [MassResult(grams=max(0.0, v * self.sd + self.mu), z=v) for v in z]

    def preprocess(self, image: ImageInput) -> torch.Tensor:
        """Pad to a black square, then resize: 3 x S x S uint8, as in the notebook.

        Padding instead of center-cropping keeps food at the frame edge, and no zoom
        is applied because apparent size in the fixed overhead rig is the mass signal.
        """
        im = to_pil(image).convert("RGB")
        w, h = im.size
        s = max(w, h)
        square = Image.new("RGB", (s, s))
        square.paste(im, ((s - w) // 2, (s - h) // 2))
        square = square.resize((self.input_size, self.input_size), Image.BILINEAR)
        return torch.from_numpy(np.array(square)).permute(2, 0, 1).contiguous()


def to_pil(image: ImageInput) -> Image.Image:
    """Accept raw image bytes (e.g. a decoded CalculateRequest.image), a file path,
    an H x W x 3 uint8 array, or a PIL image."""
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(image))
    if isinstance(image, (str, Path)):
        return Image.open(image)
    if isinstance(image, np.ndarray):
        return Image.fromarray(image)
    raise TypeError(f"unsupported image type: {type(image).__name__}")


def _load_checkpoint(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"C2 checkpoint not found: {path}")
    with path.open("rb") as f:
        if f.read(40).startswith(b"version https://git-lfs"):
            raise RuntimeError(
                f"{path} is a Git LFS pointer, not the weights. Run `git lfs pull` first."
            )
    # weights_only: the checkpoint holds only tensors and plain Python values.
    return torch.load(path, map_location="cpu", weights_only=True)

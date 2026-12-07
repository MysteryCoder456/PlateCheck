"""PlateCheck's local photo-to-nutrition API."""

import base64
import io
import os
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from PIL import Image, ImageOps, UnidentifiedImageError
from plate_check import mass_regressor, segmentation
from pydantic import Base64Bytes, BaseModel

from .fooddata import FoodReference, load_catalog


class NutritionItem(BaseModel):
    name: str
    quantity: float  # grams
    area_fraction: float
    # Totals for this item's quantity. An unidentified food has no nutrient estimate.
    kcal: float | None
    protein: float | None
    carbs: float | None
    fat: float | None


class CalculateRequest(BaseModel):
    image: Base64Bytes  # Base64 PNG (JPEG is accepted as well).


class CalculateResponse(BaseModel):
    items: list[NutritionItem]
    total_mass_g: float
    overlay_png: str
    catalog: dict[str, FoodReference]


CATALOG = load_catalog()
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 50_000_000


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = os.getenv("PLATECHECK_DEVICE") or None
    local_dir = os.getenv("PLATECHECK_C1_DIR")
    if local_dir:
        model_dir = Path(local_dir)
    else:
        cache = Path("models")
        model_dir = cache / segmentation.HF_SUBFOLDER
        if not all(
            (model_dir / file).is_file()
            for file in ("config.json", "model.safetensors")
        ):
            model_dir = segmentation.download_weights(cache)
    with ExitStack() as stack:
        app.state.segmenter = stack.enter_context(
            segmentation.FoodSegmenter(model_dir, device=device)
        )
        app.state.regressor = stack.enter_context(
            mass_regressor.FoodMassRegressor(device=device)
        )
        app.state.inference_lock = Lock()
        yield


app = FastAPI(title="PlateCheck", lifespan=lifespan)


@app.get("/")
def root():
    return "Hello, PlateCheck"


def decode_photo(data: bytes) -> Image.Image:
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Choose a photo smaller than 20 MiB.")
    try:
        with Image.open(io.BytesIO(data)) as photo:
            if photo.format not in {"PNG", "JPEG"}:
                raise HTTPException(422, "Choose a valid JPEG or PNG photo.")
            if photo.width * photo.height > MAX_PIXELS:
                raise HTTPException(413, "Choose a photo under 50 megapixels.")
            return ImageOps.exif_transpose(photo).convert("RGB")
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Choose a photo under 50 megapixels.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            422, "Could not read this photo. Choose a valid JPEG or PNG."
        ) from exc


@app.post("/calculate")
def calculate(payload: CalculateRequest, request: Request) -> CalculateResponse:
    image = decode_photo(payload.image)
    # Limit the segmentation output map for phone photos. C2 pads the original
    # aspect ratio in its own trained preprocessing routine.
    small = image.copy()
    small.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    state = request.app.state
    with state.inference_lock:
        result = state.segmenter.segment(small)
        total_mass = state.regressor.predict(image).grams

    items = []
    for name, fraction in result.items():
        grams = total_mass * fraction
        ref = CATALOG[name].per_100g
        scale = grams / 100
        items.append(
            NutritionItem(
                name=name,
                quantity=grams,
                area_fraction=fraction,
                kcal=ref.kcal * scale if ref else None,
                protein=ref.protein_g * scale if ref else None,
                carbs=ref.carbs_g * scale if ref else None,
                fat=ref.fat_g * scale if ref else None,
            )
        )

    buffer = io.BytesIO()
    segmentation.overlay(small, result.mask).save(buffer, format="PNG")
    return CalculateResponse(
        items=items,
        total_mass_g=total_mass,
        overlay_png=base64.b64encode(buffer.getvalue()).decode("ascii"),
        catalog=CATALOG,
    )

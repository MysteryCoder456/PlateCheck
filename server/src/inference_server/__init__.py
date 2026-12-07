import io
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from PIL import Image
from plate_check import mass_regressor, segmentation
from pydantic import Base64Bytes, BaseModel


class NutritionItem(BaseModel):
    """
    Represents a single nutrition item.
    Contains the item's name and macronutrient quantities in grams.
    """

    name: str
    quantity: float
    protein: float
    carbs: float
    fat: float


class CalculateRequest(BaseModel):
    """
    Represents a request to calculate the macros of food in an image.
    Image must be a base64-encoded PNG image.
    """

    image: Base64Bytes


class CalculateResponse(BaseModel):
    """
    Represents the response to a macro calculation request.
    Contains a list of items along with their macronutrients.
    """

    items: list[NutritionItem]


# Illustrative sample values, not model predictions. All quantities are in grams,
# and macros are totals for the item's quantity.
PREVIEW_ITEMS = [
    NutritionItem(name="Grilled chicken", quantity=120, protein=37.2, carbs=0, fat=4.3),
    NutritionItem(name="White rice", quantity=160, protein=4.3, carbs=45.1, fat=0.5),
    NutritionItem(name="Broccoli", quantity=80, protein=1.9, carbs=5.8, fat=0.3),
    NutritionItem(name="Avocado", quantity=50, protein=1.0, carbs=4.3, fat=7.4),
    NutritionItem(name="Egg", quantity=50, protein=6.5, carbs=0.6, fat=5.5),
]

CACHE_PATH = Path(__file__).parents[3] / ".cache"
MACRO_DATA_PATH = Path(__file__).parent / "foodseg103_nutrition.json"

seg_model_dir = segmentation.download_weights(CACHE_PATH)
macro_data: dict[str, Any] = json.loads(MACRO_DATA_PATH.read_text())  # pyright: ignore[reportExplicitAny, reportAny]

app = FastAPI()


@app.get("/")
async def root():
    return "Hello, PlateCheck"


@app.post("/calculate")
async def calculate(request: CalculateRequest) -> CalculateResponse:
    img_bytes = request.image
    img = Image.open(io.BytesIO(img_bytes))

    # Predict
    with segmentation.FoodSegmenter(seg_model_dir) as seg:
        seg_res = seg.segment(img)
    with mass_regressor.FoodMassRegressor() as reg:
        img_resized = img.resize((640, 640))
        reg_res = reg.predict(img_resized)

    total_weight = reg_res.grams
    items: list[NutritionItem] = []

    for food, frac in seg_res.area_fractions.items():
        data: dict[str, float] = macro_data["foods"].get(food) or {}  # pyright: ignore[reportAny]
        print(food, data)

        quantity = frac * total_weight
        protein = float(data.get("protein", 0)) / 100 * quantity
        carbs = float(data.get("carbs", 0)) / 100 * quantity
        fat = float(data.get("fat", 0)) / 100 * quantity

        item = NutritionItem(
            name=food,
            quantity=quantity,
            protein=protein,
            carbs=carbs,
            fat=fat,
        )
        items.append(item)

    return CalculateResponse(items=items)

"""Expose the team's FoodSeg103 nutrition lookup to the meal editor."""

import json
from importlib import resources

from pydantic import BaseModel


class NutrientValues(BaseModel):
    kcal: float
    protein_g: float
    carbs_g: float
    fat_g: float


class SourceFood(BaseModel):
    description: str
    fdc_id: int


class FoodReference(BaseModel):
    sources: list[SourceFood]
    per_100g: NutrientValues | None


def load_catalog() -> dict[str, FoodReference]:
    path = resources.files(__package__).joinpath("foodseg103_nutrition.json")
    foods = json.loads(path.read_text(encoding="utf-8"))["foods"]
    catalog = {}
    for label, entry in foods.items():
        if label == "background":
            continue
        if entry is None:
            catalog[label] = FoodReference(sources=[], per_100g=None)
            continue
        catalog[label] = FoodReference(
            sources=entry["sources"],
            per_100g=NutrientValues(
                kcal=entry["kcal"],
                protein_g=entry["protein"],
                carbs_g=entry["carbs"],
                fat_g=entry["fat"],
            ),
        )
    return catalog

# Inference server

Start the API from the repository root with the commands in the [project README](../README.md). Open the local FastAPI `/docs` page to inspect the request and response schema.

## Meal inference

`POST /calculate` accepts JSON with an `image` field containing standard Base64 PNG or JPEG bytes. A corrupt image returns HTTP 422. Images over 20 MiB or 50 megapixels return HTTP 413. The server applies EXIF orientation before inference. It preserves aspect ratio, limits the C1 overlay to 1024 pixels on its longest side and passes the original RGB image to C2's own square-padding preprocessing.

C1 segments the food area, C2 predicts total grams, and C3 multiplies each food's area fraction by the total mass. The response includes:

- `total_mass_g`, the original C2 prediction, and `overlay_png`, a Base64 PNG aligned to the meal photo.
- `items`, sorted by food area. Each contains `name`, `area_fraction`, `quantity` in grams, and `kcal`, `protein`, `carbs`, `fat` for **that portion**. Macronutrients are in grams.
- `catalog`, the reference foods available for corrections. Each named entry includes the USDA source records and FDC IDs, and `per_100g` values in kcal or grams. The UI applies the same reference values to edited portions.

When C1 finds no food, the item list is empty and C2's independent mass estimate is retained. The user can add foods manually. Unidentified ingredients keep their estimated mass and have null nutrition. The UI marks totals as partial until the user identifies or removes them.

## Nutrition reference

The UI and server use the team's checked-in [FoodSeg103 nutrition table](src/inference_server/foodseg103_nutrition.json). Each named class carries its per-100-g nutrient values and original USDA records. Broad classes such as chicken/duck can have several sources. The catch-all class retains its mass and has no assigned nutrition. Area-based estimates can misallocate portions when foods have different heights or densities.

To regenerate the team's table, configure the USDA key as described in [example.env](../example.env) and run `uv run server/src/inference_server/fetch_nutrition.py`. Serving the checked-in table works offline.

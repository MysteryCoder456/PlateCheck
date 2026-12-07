"""Fetch macronutrient data for every FoodSeg103 label from USDA FoodData Central.

Each label is pinned to one or more SR Legacy foods by FDC ID (SR Legacy is frozen,
so the IDs and values never change). When a label covers several foods, such as
"chicken duck", the foods' values are averaged. Labels with no food ("background",
"other ingredients") are written as null.

Values are per 100 g, as USDA reports them. The result is written to
foodseg103_nutrition.json next to this file.

Run it by path from the repo root (`python -m` would import the package's __init__,
which downloads model weights):
    uv run --package inference-server python server/src/inference_server/fetch_nutrition.py

The API key is read from FDC_API_KEY (free at https://fdc.nal.usda.gov/api-key-signup).
Without one, DEMO_KEY is used; it allows only a few requests an hour, which is enough
here because the IDs are fetched 20 at a time.
"""

import json
import os
import statistics
import urllib.request
from importlib import resources
from pathlib import Path

import dotenv

_ = dotenv.load_dotenv()

API_URL = "https://api.nal.usda.gov/fdc/v1/foods"
BATCH_SIZE = 20  # the most IDs the /foods endpoint accepts in one request
OUTPUT_PATH = Path(__file__).parent / "foodseg103_nutrition.json"

# USDA nutrient numbers, mapped to the keys written to the JSON file.
NUTRIENTS = {"208": "kcal", "203": "protein", "205": "carbs", "204": "fat"}

# FoodSeg103 label -> SR Legacy FDC IDs. Comments give each food's USDA description.
LABEL_FOODS: dict[str, list[int]] = {
    "background": [],
    "candy": [167990],  # Candies, hard
    "egg tart": [172783],  # Pie, egg custard, commercially prepared
    "french fries": [170437],  # Potatoes, french fried, regular cut, oven-heated
    "chocolate": [170272],  # Chocolate, dark, 60-69% cacao solids
    "biscuit": [174950],  # Cookies, butter, commercially prepared, enriched
    "popcorn": [167959],  # Snacks, popcorn, air-popped
    "pudding": [169608],  # Puddings, vanilla, ready-to-eat
    "ice cream": [167575],  # Ice creams, vanilla
    "cheese butter": [173414, 173410],  # Cheese, cheddar; Butter, salted
    "cake": [174945],  # Cake, yellow, commercially prepared, with vanilla frosting
    "wine": [173190],  # Alcoholic beverage, wine, table, red
    "milkshake": [170884],  # Milk shakes, thick vanilla
    "coffee": [171890],  # Beverages, coffee, brewed, prepared with tap water
    "juice": [169098],  # Orange juice, raw
    "milk": [171265],  # Milk, whole, 3.25% milkfat, with added vitamin D
    "tea": [173227],  # Beverages, tea, black, brewed, prepared with tap water
    "almond": [170567],  # Nuts, almonds
    "red beans": [173728],  # Beans, adzuki, mature seeds, cooked, boiled, without salt
    "cashew": [170162],  # Nuts, cashew nuts, raw
    "dried cranberries": [171723],  # Cranberries, dried, sweetened
    "soy": [174299],  # Soybeans, mature seeds, cooked, boiled, with salt
    "walnut": [170187],  # Nuts, walnuts, english
    "peanut": [172430],  # Peanuts, all types, raw
    "egg": [173424],  # Egg, whole, cooked, hard-boiled
    "apple": [171688],  # Apples, raw, with skin
    "date": [168191],  # Dates, medjool
    "apricot": [171697],  # Apricots, raw
    "avocado": [171705],  # Avocados, raw, all commercial varieties
    "banana": [173944],  # Bananas, raw
    "strawberry": [167762],  # Strawberries, raw
    "cherry": [171719],  # Cherries, sweet, raw
    "blueberry": [171711],  # Blueberries, raw
    "raspberry": [167755],  # Raspberries, raw
    "mango": [169910],  # Mangos, raw
    "olives": [169094],  # Olives, ripe, canned (small-extra large)
    "peach": [169928],  # Peaches, yellow, raw
    "lemon": [167746],  # Lemons, raw, without peel
    "pear": [169118],  # Pears, raw
    "fig": [173021],  # Figs, raw
    "pineapple": [169124],  # Pineapple, raw, all varieties
    "grape": [174683],  # Grapes, red or green (European type), raw
    "kiwi": [168153],  # Kiwifruit, green, raw
    "melon": [169092],  # Melons, cantaloupe, raw
    "orange": [169097],  # Oranges, raw, all commercial varieties
    "watermelon": [167765],  # Watermelon, raw
    "steak": [168727],  # Beef, top sirloin steak, lean and fat, broiled
    "pork": [167821],  # Pork, fresh, loin, lean and fat, roasted
    "chicken duck": [
        171450,  # Chicken, broilers or fryers, meat and skin, cooked, roasted
        172409,  # Duck, domesticated, meat and skin, cooked, roasted
    ],
    "sausage": [174578],  # Pork sausage, link/patty, cooked, pan-fried
    "fried meat": [171448],  # Chicken, broilers or fryers, meat and skin, fried, batter
    "lamb": [172546],  # Lamb, composite of retail cuts, lean and fat, cooked
    "sauce": [171192],  # Sauce, pasta, spaghetti/marinara, ready-to-serve
    "crab": [174205],  # Crustaceans, crab, blue, cooked, moist heat
    "fish": [171956],  # Fish, cod, Atlantic, cooked, dry heat
    "shellfish": [171975],  # Mollusks, clam, mixed species, cooked, moist heat
    "shrimp": [175180],  # Crustaceans, shrimp, cooked
    "soup": [172909],  # Soup, chicken noodle, canned, prepared with equal volume water
    "bread": [174924],  # Bread, white, commercially prepared
    "corn": [169999],  # Corn, sweet, yellow, cooked, boiled, drained, without salt
    "hamburg": [170693],  # Fast foods, hamburger; single, regular patty; plain
    "pizza": [170317],  # Pizza, cheese topping, regular crust, frozen, cooked
    "hanamaki baozi": [172793],  # Rolls, dinner, plain (SR Legacy has no steamed bun)
    "wonton dumplings": [169773],  # Potsticker or wonton, pork and vegetable, frozen
    "pasta": [169737],  # Pasta, cooked, enriched, without added salt
    "noodles": [168919],  # Noodles, egg, cooked, enriched, with added salt
    "rice": [168878],  # Rice, white, long-grain, regular, enriched, cooked
    "pie": [175011],  # Pie, apple, commercially prepared, enriched flour
    "tofu": [172475],  # Tofu, raw, firm, prepared with calcium sulfate
    "eggplant": [169228],  # Eggplant, raw
    "potato": [170440],  # Potatoes, boiled, cooked without skin, flesh, without salt
    "garlic": [169230],  # Garlic, raw
    "cauliflower": [169986],  # Cauliflower, raw
    "tomato": [170457],  # Tomatoes, red, ripe, raw, year round average
    "kelp": [168457],  # Seaweed, kelp, raw
    "seaweed": [170496],  # Seaweed, wakame, raw
    "spring onion": [170005],  # Onions, spring or scallions, raw
    "rape": [170390],  # Cabbage, chinese (pak-choi), raw
    "ginger": [169231],  # Ginger root, raw
    "okra": [169260],  # Okra, raw
    "lettuce": [169249],  # Lettuce, green leaf, raw
    "pumpkin": [168448],  # Pumpkin, raw
    "cucumber": [168409],  # Cucumber, with peel, raw
    "white radish": [168451],  # Radishes, oriental, raw
    "carrot": [170393],  # Carrots, raw
    "asparagus": [168389],  # Asparagus, raw
    "bamboo shoots": [169210],  # Bamboo shoots, raw
    "broccoli": [170379],  # Broccoli, raw
    "celery stick": [169988],  # Celery, raw
    "cilantro mint": [
        169997,  # Coriander (cilantro) leaves, raw
        173475,  # Spearmint, fresh
    ],
    "snow peas": [170010],  # Peas, edible-podded, raw
    "cabbage": [169975],  # Cabbage, raw
    "bean sprouts": [169957],  # Mung beans, mature seeds, sprouted, raw
    "onion": [170000],  # Onions, raw
    "pepper": [170427],  # Peppers, sweet, green, raw
    "green beans": [169961],  # Beans, snap, green, raw
    "French beans": [169961],  # Beans, snap, green, raw (haricots verts)
    "king oyster mushroom": [168580],  # Mushrooms, oyster, raw (no king oyster)
    "shiitake": [169242],  # Mushrooms, shiitake, raw
    "enoki mushroom": [169382],  # Mushrooms, enoki, raw
    "oyster mushroom": [168580],  # Mushrooms, oyster, raw
    "white button mushroom": [169251],  # Mushrooms, white, raw
    "salad": [
        169249,  # Lettuce, green leaf, raw
        170457,  # Tomatoes, red, ripe, raw, year round average
        168409,  # Cucumber, with peel, raw
        170393,  # Carrots, raw
    ],
    "other ingredients": [],
}


def load_labels() -> list[str]:
    # Read the file directly rather than importing plate_check.segmentation, which
    # pulls in torch and transformers.
    path = resources.files("plate_check") / "segmentation" / "foodseg103_labels.json"
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_foods(fdc_ids: list[int], api_key: str) -> dict[int, dict]:
    """Return {fdc_id: {"description": ..., <nutrient key>: amount per 100 g}}."""
    foods: dict[int, dict] = {}
    for start in range(0, len(fdc_ids), BATCH_SIZE):
        batch = fdc_ids[start : start + BATCH_SIZE]
        body = json.dumps(
            {
                "fdcIds": batch,
                "format": "abridged",
                "nutrients": [int(n) for n in NUTRIENTS],
            }
        ).encode()
        request = urllib.request.Request(
            f"{API_URL}?api_key={api_key}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            results = json.load(response)

        for food in results:
            amounts = {
                NUTRIENTS[n["number"]]: n["amount"]
                for n in food["foodNutrients"]
                if n.get("number") in NUTRIENTS
            }
            missing = set(NUTRIENTS.values()) - amounts.keys()
            if missing:
                raise RuntimeError(
                    f"FDC {food['fdcId']} has no data for {sorted(missing)}"
                )
            foods[food["fdcId"]] = {"description": food["description"], **amounts}

    absent = set(fdc_ids) - foods.keys()
    if absent:
        raise RuntimeError(
            f"FoodData Central returned no food for FDC IDs {sorted(absent)}"
        )
    return foods


def main() -> None:
    labels = load_labels()
    unmapped = [label for label in labels if label not in LABEL_FOODS]
    extra = [label for label in LABEL_FOODS if label not in labels]
    if unmapped or extra:
        raise SystemExit(
            f"Label mapping is out of date. Unmapped: {unmapped}; unknown: {extra}"
        )

    api_key = os.environ.get("FDC_API_KEY", "DEMO_KEY")
    fdc_ids = sorted({fdc_id for ids in LABEL_FOODS.values() for fdc_id in ids})
    print(f"Fetching {len(fdc_ids)} foods from FoodData Central...")
    foods = fetch_foods(fdc_ids, api_key)

    nutrition: dict[str, dict | None] = {}
    for label in labels:
        ids = LABEL_FOODS[label]
        if not ids:
            nutrition[label] = None
            continue
        entry = {
            key: round(statistics.fmean(foods[i][key] for i in ids), 2)
            for key in NUTRIENTS.values()
        }
        entry["sources"] = [
            {"fdc_id": i, "description": foods[i]["description"]} for i in ids
        ]
        nutrition[label] = entry

    output = {
        "source": "USDA FoodData Central, SR Legacy",
        "basis": "per 100 g; kcal in kilocalories, protein, carbs and fat in grams",
        "foods": nutrition,
    }
    OUTPUT_PATH.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(labels)} labels to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

# PlateCheck

CS539 Integration Project

## Setup

Install [Git LFS](https://git-lfs.com) and run `git lfs pull` to fetch the C2 mass checkpoint. C1 downloads its pinned segmentation checkpoint from Hugging Face on first use.

Run `uv sync --all-packages` to install all required dependencies.

## FoodSeg103 nutrition lookup

The server's [USDA lookup table](server/src/inference_server/foodseg103_nutrition.json) gives representative foods and their FoodData Central IDs for 102 of the 103 food labels. Background and `other ingredients` have no nutrient profile. Each profile gives energy (kcal), protein (g), carbohydrate (g), and fat (g) per 100 g.

Section 5.1 of the [C1 notebook](notebooks/c1_sample_run.ipynb) runs the mass model on the original rice and chicken photos. It splits each predicted mass by segmented food area and applies the same lookup table used by the server. The server currently resizes the input to a square before calling C2, so the API and notebook can return different mass estimates for a rectangular photo.

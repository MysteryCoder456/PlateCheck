# PlateCheck frontend

Follow the [local startup instructions](../README.md) to start the API and the Streamlit app.

Upload a top-down PNG or JPEG and select **Analyze photo**. The page shows the original photo, segmentation overlay, model-estimated plate mass and editable food portions. Review the original detections in the expander. Change a name or amount, or add and remove foods, to recalculate calories, protein, carbs and fat locally. The USDA references identify the representative food behind each estimate. Unidentified items retain their grams while the page marks nutrition as partial. A new photo starts a fresh review.

`platecheck_ui/client.py` sends the photo to the configured server. `platecheck_ui/nutrition.py` calculates totals from the reviewed portions. No model inference runs during food edits.

## Try the verified example

Select [this sample meal](tests/fixtures/dish_1561662054.png) in the uploader. The photo is from [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k), Q. Thames et al., used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The fixture is an overhead RGB image of dish 1561662054.

Use this training-split example to check that item grams sum to the plate estimate and that changing a portion updates energy and macros. Nutrition5k records 292 g and 419.44 kcal for this dish.

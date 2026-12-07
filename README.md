# PlateCheck

PlateCheck estimates food portions and nutrition from a top-down meal photo. Review the detected foods in Streamlit, correct a label or portion, or add and remove items to update the meal totals.

## Run locally

Install Git LFS and uv. From the checkout root:

```sh
git lfs pull
uv sync --all-packages --locked
uv run --all-packages --locked uvicorn inference_server:app --host 127.0.0.1 --port 8000
```

Leave the server running. In a second terminal, from the same directory:

```sh
uv run --all-packages --locked streamlit run frontend/app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. Choose a PNG or JPEG, select **Analyze photo**, then review the estimated plate mass, segmentation overlay, food labels and grams. The form recalculates energy, protein, carbs and fat when an item changes. Select a second photo to start a new meal.

The C2 checkpoint is tracked by Git LFS. On first start, C1 downloads the team's pinned FoodSeg103 checkpoint from Hugging Face into `models/`. To use an existing offline copy, set `PLATECHECK_C1_DIR` to the directory containing `config.json` and `model.safetensors`. Set `PLATECHECK_DEVICE=cpu` for CPU inference. The frontend defaults to `http://127.0.0.1:8000`; set `PLATECHECK_API_URL` when running the API elsewhere.

## Verification

```sh
uv run --all-packages --locked python -m unittest discover -s server/tests
uv run --all-packages --locked python -m unittest discover -s frontend/tests
```

For a real-model smoke test, start the API, set `PLATECHECK_TEST_PHOTO` to a top-down photo with recognizable foods, and rerun the frontend tests. The test sends the photo to the configured API, checks the displayed energy and mass allocation, edits a portion, and clears the upload.

See [the API and nutrition reference](server/README.md) for units, mapping choices and limitations.

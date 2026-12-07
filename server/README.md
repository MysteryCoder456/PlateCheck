# Inference Server

## Run Dev Server

You must first run the following script to fetch and store nutritional data
for the food segmenter labels:

```py
uv run server/src/inference_server/fetch_nutrition.py
```

Then, use command `uv run fastapi dev server/src/inference_server` to run the
server in dev mode.

"""Review a model-estimated meal and correct food names or portions."""

import base64
import hashlib
from io import BytesIO

import streamlit as st
from PIL import Image, ImageOps
from platecheck_ui.client import InferenceError, analyze
from platecheck_ui.models import FoodItem, Nutrients
from platecheck_ui.nutrition import meal_nutrients

st.set_page_config(page_title="PlateCheck", page_icon="🍽️", layout="wide")
st.title("PlateCheck")
photo_col, result_col = st.columns([1, 1.2], gap="large")
state = st.session_state

with photo_col:
    photo = st.file_uploader(
        "Top-down meal photo", type=["png", "jpg", "jpeg"], max_upload_size=20
    )
    data = photo.getvalue() if photo else b""
    photo_id = hashlib.sha256(data).hexdigest() if data else None
    if state.get("photo_id") != photo_id:
        state.update(photo_id=photo_id, result=None, rows=[], next_id=0)
    if not data:
        st.stop()
    if len(data) > 20 * 1024 * 1024:
        st.error("Choose a photo smaller than 20 MiB.")
        st.stop()
    # Preview the same orientation used by the inference server.
    try:
        with Image.open(BytesIO(data)) as original:
            if (
                original.format not in {"PNG", "JPEG"}
                or original.width * original.height > 50_000_000
            ):
                raise ValueError("Unsupported photo")
            preview = ImageOps.exif_transpose(original).convert("RGB")
            preview.thumbnail((1024, 1024))
            st.image(preview, caption="Meal photo", width="stretch")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("Choose a readable JPEG or PNG under 50 megapixels.")
        st.stop()

    if not state.get("result"):
        if st.button("Analyze photo", type="primary"):
            try:
                with st.spinner("Analyzing meal…"):
                    result = analyze(data)
            except InferenceError as exc:
                st.error(str(exc))
                st.stop()
            state.result = result
            state.rows = [
                {"id": i, "name": item["name"], "grams": item["quantity"]}
                for i, item in enumerate(result["items"])
            ]
            state.next_id = len(state.rows)
            st.rerun()
        st.stop()

    result = state.result
    st.image(
        base64.b64decode(result["overlay_png"]),
        caption="Detected food regions",
        width="stretch",
    )
    st.caption(f"Model-estimated plate mass: {result['total_mass_g']:.1f} g")
    if result["items"]:
        with st.expander("Original model estimates"):
            st.table(
                [
                    {
                        "Food": item["name"],
                        "Food area (%)": round(100 * item["area_fraction"], 1),
                        "Estimated mass (g)": round(item["quantity"], 1),
                    }
                    for item in result["items"]
                ]
            )

with result_col:
    summary = st.container()
    st.subheader("Review your meal")
    if not result["items"]:
        st.info(
            "No food region was detected. Add an item manually or choose another photo."
        )
    catalog = result["catalog"]
    names = sorted(catalog, key=str.casefold)
    known_items = []
    unknown = []
    for row in state.rows:
        uid = f"{photo_id}_{row['id']}"
        name_col, grams_col, remove_col = st.columns(
            [2, 1, 1], vertical_alignment="bottom"
        )
        name = name_col.selectbox(
            "Food", names, index=names.index(row["name"]), key=f"name_{uid}"
        )
        grams = grams_col.number_input(
            "Grams",
            min_value=0.0,
            value=float(row["grams"]),
            step=1.0,
            format="%.2f",
            key=f"grams_{uid}",
        )
        row.update(name=name, grams=grams)
        if remove_col.button("Remove", key=f"remove_{uid}"):
            state.rows.remove(row)
            st.rerun()
        ref = catalog[name]["per_100g"]
        if ref is not None:
            known_items.append(
                FoodItem(name, grams, Nutrients(**{k: v / 100 for k, v in ref.items()}))
            )
        elif grams > 0:
            unknown.append(name)

    with st.form(f"add_{photo_id}", clear_on_submit=True):
        add_col, amount_col = st.columns([2, 1])
        new_name = add_col.selectbox("Food to add", names)
        new_grams = amount_col.number_input("Grams to add", min_value=0.0, value=100.0)
        if st.form_submit_button("Add item"):
            state.rows.append(
                {"id": state.next_id, "name": new_name, "grams": new_grams}
            )
            state.next_id += 1
            st.rerun()

    with summary:
        st.subheader("Nutrition totals")
        show_totals = bool(known_items) or (not unknown and bool(result["items"]))
        if unknown:
            st.warning(
                "Partial totals. Choose a specific food for unidentified ingredients to include their nutrients."
            )
        total = meal_nutrients(known_items)
        st.metric("Energy", f"{total.kcal:.1f} kcal" if show_totals else "—")
        cols = st.columns(3)
        for col, label, value in zip(
            cols,
            ("Protein", "Carbs", "Fat"),
            (total.protein_g, total.carbs_g, total.fat_g),
        ):
            col.metric(label, f"{value:.1f} g" if show_totals else "—")
        st.caption(
            f"Reviewed item mass: {sum(row['grams'] for row in state.rows):.1f} g"
        )
    if known_items:
        with st.expander("USDA food references"):
            for name in dict.fromkeys(item.name for item in known_items):
                ref = catalog[name]
                st.write(name)
                for source in ref["sources"]:
                    st.markdown(
                        f"{source['description']} · [FDC {source['fdc_id']}](https://fdc.nal.usda.gov/food-details/{source['fdc_id']}/nutrients)"
                    )

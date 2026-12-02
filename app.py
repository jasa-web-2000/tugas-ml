import json
import joblib
import pandas as pd
import streamlit as st

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

st.write("### DEBUG FILE")
st.write("Lokasi app.py:", str(BASE_DIR))
st.write("Daftar file:", os.listdir(BASE_DIR))

st.write(
    "Model tersedia:",
    (BASE_DIR / "best_thyroid_pipeline.joblib").exists()
)

st.write(
    "Schema tersedia:",
    (BASE_DIR / "feature_schema.json").exists()
)

st.set_page_config(page_title="Prediksi Kekambuhan Tiroid", page_icon="🩺", layout="centered")
st.title("Prediksi Kekambuhan Kanker Tiroid")
st.caption("Demo machine learning untuk pembelajaran — bukan alat diagnosis medis.")

@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "best_thyroid_pipeline.joblib")
    with open(BASE_DIR / "feature_schema.json", "r", encoding="utf-8") as f:
        schema = json.load(f)
    return model, schema

try:
    model, schema = load_artifacts()
except Exception as e:
    st.error("Artefak model belum tersedia. Letakkan best_thyroid_pipeline.joblib dan feature_schema.json satu folder dengan app.py.")
    st.stop()

st.info(f"Model yang digunakan: {schema['model_name']}")

with st.form("prediction_form"):
    values = {}
    for feature in schema["features"]:
        if feature in schema["numeric_features"]:
            low = int(schema.get("age_min", 0))
            high = int(schema.get("age_max", 100))
            values[feature] = st.number_input(
                feature, min_value=low, max_value=max(high, low + 1),
                value=max(low, min(40, high)), step=1
            )
        else:
            options = schema["categories"].get(feature, [])
            if not options:
                st.warning(f"Tidak ada pilihan kategori untuk {feature}; nilai default kosong digunakan.")
                values[feature] = ""
            else:
                values[feature] = st.selectbox(feature, options)

    submitted = st.form_submit_button("Prediksi")

if submitted:
    input_df = pd.DataFrame([values], columns=schema["features"])
    pred = int(model.predict(input_df)[0])
    proba = model.predict_proba(input_df)[0]

    if pred == 1:
        st.error("Hasil model: Terprediksi kambuh (kelas 1)")
    else:
        st.success("Hasil model: Terprediksi tidak kambuh (kelas 0)")

    st.write(f"Probabilitas tidak kambuh: **{proba[0]:.1%}**")
    st.write(f"Probabilitas kambuh: **{proba[1]:.1%}**")
    st.caption("Prediksi ini bersifat eksperimental dan tidak boleh dijadikan dasar diagnosis atau keputusan terapi.")

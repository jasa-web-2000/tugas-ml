import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Kekambuhan Kanker Tiroid", page_icon="🩺")

@st.cache_resource
def load_artifacts():
    model = joblib.load("best_thyroid_pipeline")
    with open("feature_schema.json") as f:
        info = json.load(f)
    with open("options.json") as f:
        options = json.load(f)
    return model, info, options

model, info, options = load_artifacts()

st.title("🩺 Prediksi Risiko Kekambuhan Kanker Tiroid")
st.caption(f"Model: {info['name']} · Threshold keputusan: {info['threshold']:.3f}")
st.warning(
    "Aplikasi ini adalah **alat bantu eksplorasi akademik**, bukan alat diagnosis. "
    "Keputusan klinis harus dilakukan oleh tenaga medis."
)


def build_features(inp: dict) -> pd.DataFrame:
    """Harus identik dengan feature engineering di train.py."""
    df = pd.DataFrame([inp])
    df["Age_Group"] = pd.cut(df["Age"], bins=[0, 18, 40, 60, 100],
                             labels=["Anak_Remaja", "Dewasa_Muda", "Dewasa", "Lansia"],
                             include_lowest=True).astype(object).fillna("Tidak_Diketahui")
    df["Jumlah_Faktor_Risiko"] = (
        (df["Smoking"] == "Yes").astype(int)
        + (df["Hx Smoking"] == "Yes").astype(int)
        + (df["Hx Radiotherapy"] == "Yes").astype(int)
        + (df["Adenopathy"] == "Yes").astype(int)
    )
    return df


with st.form("form_pasien"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Usia (tahun)", min_value=8, max_value=100, value=50)
        gender = st.selectbox("Jenis kelamin", options["Gender"])
        smoking = st.selectbox("Merokok saat ini", options["Smoking"])
        hx_smoking = st.selectbox("Riwayat merokok", options["Hx Smoking"])
        hx_rt = st.selectbox("Riwayat radioterapi", options["Hx Radiotherapy"])
        adenopathy = st.selectbox("Pembesaran kelenjar getah bening (adenopati)", options["Adenopathy"])
    with col2:
        thyroid = st.selectbox("Fungsi tiroid", options["Thyroid Function"])
        pathology = st.selectbox("Jenis patologi", options["Pathology"])
        risk = st.selectbox("Tingkat risiko", options["Risk"])
        stage = st.selectbox("Stadium", options["Stage"])
        response = st.selectbox("Respons terhadap terapi", options["Response"])
    submitted = st.form_submit_button("Hitung prediksi")

if submitted:
    inp = {
        "Age": age, "Gender": gender, "Smoking": smoking, "Hx Smoking": hx_smoking,
        "Hx Radiotherapy": hx_rt, "Thyroid Function": thyroid, "Adenopathy": adenopathy,
        "Pathology": pathology, "Risk": risk, "Stage": stage, "Response": response,
    }
    X = build_features(inp)
    prob = float(model.predict_proba(X)[0, 1])
    label = prob >= info["threshold"]

    st.metric("Estimasi probabilitas kekambuhan", f"{prob:.1%}")
    if label:
        st.error("Model mengklasifikasikan pasien ini **berisiko kambuh** → perlu pemantauan lanjutan.")
    else:
        st.success("Model mengklasifikasikan pasien ini **berisiko rendah** menurut data historis.")
    st.caption("Dataset memiliki ~10% kasus kambuh; probabilitas model cenderung rendah secara umum.")
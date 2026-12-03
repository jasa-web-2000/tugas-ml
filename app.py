import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import sklearn

# Set page configuration
st.set_page_config(
    page_title="Prediksi Kekambuhan Kanker Tiroid",
    page_icon="🎗️",
    layout="centered"
)

# Load files & model
@st.cache_resource
def load_assets():
    model = joblib.load("best_model.joblib")
    with open("options.json", "r") as f:
        options = json.load(f)
    with open("best_model_info.json", "r") as f:
        model_info = json.load(f)
    return model, options, model_info

try:
    model, options, model_info = load_assets()
    best_threshold = model_info.get("threshold", 0.5)
    model_name = model_info.get("name", "Model")
except Exception as e:
    st.error("⚠️ **Terjadi Kesalahan Kompatibilitas Model**")
    st.info(f"Versi scikit-learn saat ini: {sklearn.__version__}")
    st.write("**Solusi:** Pastikan Anda menjalankan aplikasi Streamlit di dalam environment/lingkungan virtual yang sama dengan tempat model dilatih.")
    st.code("pip install -U scikit-learn joblib", language="bash")
    st.error(f"Detail Error: {e}")
    st.stop()

st.title("🎗️ Prediksi Kekambuhan Kanker Tiroid")
st.write(f"Aplikasi ini menggunakan model terbaik hasil pelatihan: **{model_name}** dengan threshold optimal **{best_threshold:.3f}**.")

st.markdown("---")
st.subheader("Input Data Pasien")

# Buat form input berdasarkan data unik dari options.json
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Usia (Age)", min_value=1, max_value=100, value=35, step=1)
    gender = st.selectbox("Jenis Kelamin (Gender)", options=options["Gender"])
    smoking = st.selectbox("Merokok (Smoking)", options=options["Smoking"])
    hx_smoking = st.selectbox("Riwayat Merokok (Hx Smoking)", options=options["Hx Smoking"])
    hx_radiotherapy = st.selectbox("Riwayat Radioterapi (Hx Radiotherapy)", options=options["Hx Radiotherapy"])

with col2:
    thyroid_function = st.selectbox("Fungsi Tiroid (Thyroid Function)", options=options["Thyroid Function"])
    adenopathy = st.selectbox("Limfadenopati (Adenopathy)", options=options["Adenopathy"])
    pathology = st.selectbox("Patologi (Pathology)", options=options["Pathology"])
    risk = st.selectbox("Faktor Risiko (Risk)", options=options["Risk"])
    stage = st.selectbox("Stadium (Stage)", options=options["Stage"])
    response = st.selectbox("Respons Terapi (Response)", options=options["Response"])

# Hitung fitur tambahan (Feature Engineering)
age_group = "Dewasa"
if age <= 18:
    age_group = "Anak_Remaja"
elif age <= 40:
    age_group = "Dewasa_Muda"
elif age <= 60:
    age_group = "Dewasa"
else:
    age_group = "Lansia"

jumlah_faktor_risiko = (
    (1 if smoking == "Yes" else 0) +
    (1 if hx_smoking == "Yes" else 0) +
    (1 if hx_radiotherapy == "Yes" else 0) +
    (1 if adenopathy == "Yes" else 0)
)

# Gabungkan menjadi DataFrame
input_data = pd.DataFrame([{
    "Age": age,
    "Gender": gender,
    "Smoking": smoking,
    "Hx Smoking": hx_smoking,
    "Hx Radiotherapy": hx_radiotherapy,
    "Thyroid Function": thyroid_function,
    "Adenopathy": adenopathy,
    "Pathology": pathology,
    "Risk": risk,
    "Stage": stage,
    "Response": response,
    "Age_Group": age_group,
    "Jumlah_Faktor_Risiko": jumlah_faktor_risiko
}])

st.markdown("---")
if st.button("Prediksi Kekambuhan", use_container_width=True):
    # Melakukan prediksi probabilitas
    proba = model.predict_proba(input_data)[0, 1]
    prediction = 1 if proba >= best_threshold else 0
    
    st.subheader("Hasil Prediksi:")
    
    # Menampilkan progress bar probabilitas
    st.write(f"Probabilitas Kambuh: **{proba:.1%}** (Threshold keputusan: {best_threshold:.1%})")
    st.progress(float(proba))
    
    if prediction == 1:
        st.error("⚠️ **Prediksi: Berisiko Kambuh (Recurred)**")
        st.write("Pasien menunjukkan indikasi tinggi untuk mengalami kekambuhan kanker tiroid berdasarkan pola historis data model.")
    else:
        st.success("✅ **Prediksi: Tidak Berisiko Kambuh (Tidak / Remisi)**")
        st.write("Pasien menunjukkan probabilitas rendah untuk kekambuhan kanker tiroid.")


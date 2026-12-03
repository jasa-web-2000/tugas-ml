import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load model
@st.cache_resource
def load_model():
    with open("best_thyroid_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# Judul Aplikasi
st.set_page_config(page_title="Prediksi Kekambuhan Kanker Tiroid", layout="centered")
st.title("🩺 Aplikasi Prediksi Kekambuhan Kanker Tiroid")
st.write("Aplikasi ini menggunakan model **Decision Tree** untuk memprediksi probabilitas dan status kekambuhan kanker tiroid berdasarkan fitur klinis pasien.")

st.sidebar.header("Input Parameter Pasien")

# Form Input berdasarkan fitur X
age = st.sidebar.number_input("Umur (Age)", min_value=1, max_value=120, value=50, step=1)
gender = st.sidebar.selectbox("Jenis Kelamin (Gender)", ["Female", "Male"])
smoking = st.sidebar.selectbox("Merokok (Smoking)", ["No", "Yes"])
hx_smoking = st.sidebar.selectbox("Riwayat Merokok (Hx Smoking)", ["No", "Yes"])
hx_radiotherapy = st.sidebar.selectbox("Riwayat Radioterapi (Hx Radiotherapy)", ["No", "Yes"])
thyroid_function = st.sidebar.selectbox("Fungsi Tiroid (Thyroid Function)", 
    ["Euthyroid", "Clinical Hyperthyroid", "Clinical Hypothyroid", "Subclinical Hyperthyroid", "Subclinical Hypothyroid"])
adenopathy = st.sidebar.selectbox("Adenopati (Adenopathy)", ["No", "Left", "Right", "Bilateral", "Extensive", "Posterior"])
pathology = st.sidebar.selectbox("Patologi (Pathology)", ["Papillary", "Follicular", "Medullary", "Anaplastic"])
risk = st.sidebar.selectbox("Risiko (Risk)", ["Low", "Intermediate", "High"])
stage = st.sidebar.selectbox("Stadium (Stage)", ["I", "II", "III", "IVA", "IVB"])

# Membuat DataFrame Input
input_data = pd.DataFrame({
    'Age': [age],
    'Gender': [gender],
    'Smoking': [smoking],
    'Hx Smoking': [hx_smoking],
    'Hx Radiotherapy': [hx_radiotherapy],
    'Thyroid Function': [thyroid_function],
    'Adenopathy': [adenopathy],
    'Pathology': [pathology],
    'Risk': [risk],
    'Stage': [stage]
})

st.subheader("Data Pasien Yang Dimasukkan:")
st.write(input_data)

if st.button("Prediksi Kekambuhan"):
    # Melakukan prediksi
    prediction = model.predict(input_data)[0]
    prediction_proba = model.predict_proba(input_data)[0]
    
    st.subheader("Hasil Analisis Model:")
    
    if prediction == 1:
        st.error(f"🚨 **Hasil Prediksi:** Berpotensi **Kambuh (Recurred)** dengan keyakinan {prediction_proba[1]:.2%}.")
    else:
        st.success(f"✅ **Hasil Prediksi:** Diprediksi **Tidak Kambuh (No Recurrence)** dengan keyakinan {prediction_proba[0]:.2%}.")
        
    # Menampilkan visualisasi persentase
    st.write(f"- Probabilitas Tidak Kambuh: {prediction_proba[0]:.2%}")
    st.write(f"- Probabilitas Kambuh: {prediction_proba[1]:.2%}")

st.info("Catatan: Aplikasi ini dibuat untuk tujuan edukasi dan pembelajaran model machine learning, bukan untuk diagnosis medis resmi.")

import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "best_model.pkl"

st.set_page_config(
    page_title="Prediksi Risiko Stroke",
    page_icon="🧠",
    layout="centered",
)


@st.cache_resource
def load_model(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


YA_TIDAK = {0: "Tidak", 1: "Ya"}

st.title("🧠 Prediksi Risiko Stroke")
st.write(
    "Masukkan data pasien di bawah ini. Model akan memperkirakan kemungkinan "
    "pasien mengalami stroke berdasarkan data tersebut."
)

if not MODEL_PATH.exists():
    st.error(
        f"File model `{MODEL_PATH.name}` tidak ditemukan. "
        "Letakkan `best_model.pkl` di folder yang sama dengan `app.py`."
    )
    st.stop()

model = load_model(MODEL_PATH)

st.subheader("Data Pasien")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Jenis kelamin", ["Female", "Male", "Other"])
    age = st.number_input("Usia (tahun)", min_value=0.0, max_value=120.0, value=40.0, step=1.0)
    ever_married = st.selectbox("Pernah menikah?", ["Yes", "No"])
    work_type = st.selectbox(
        "Jenis pekerjaan",
        ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
        format_func=lambda x: {
            "Private": "Swasta",
            "Self-employed": "Wiraswasta",
            "Govt_job": "Pegawai pemerintah",
            "children": "Anak-anak",
            "Never_worked": "Belum pernah bekerja",
        }[x],
    )
    residence_type = st.selectbox(
        "Tipe tempat tinggal",
        ["Urban", "Rural"],
        format_func=lambda x: {"Urban": "Perkotaan", "Rural": "Pedesaan"}[x],
    )

with col2:
    hypertension = st.selectbox("Hipertensi?", [0, 1], format_func=lambda x: YA_TIDAK[x])
    heart_disease = st.selectbox("Penyakit jantung?", [0, 1], format_func=lambda x: YA_TIDAK[x])
    avg_glucose_level = st.number_input(
        "Rata-rata kadar glukosa (mg/dL)",
        min_value=40.0,
        max_value=350.0,
        value=100.0,
        step=0.1,
    )
    bmi_unknown = st.checkbox("BMI tidak diketahui")
    bmi = st.number_input(
        "BMI (kg/m²)",
        min_value=5.0,
        max_value=100.0,
        value=25.0,
        step=0.1,
        disabled=bmi_unknown,
    )
    smoking_status = st.selectbox(
        "Status merokok",
        ["never smoked", "formerly smoked", "smokes", "Unknown"],
        format_func=lambda x: {
            "never smoked": "Tidak pernah merokok",
            "formerly smoked": "Mantan perokok",
            "smokes": "Perokok aktif",
            "Unknown": "Tidak diketahui",
        }[x],
    )

st.subheader("Pengaturan Prediksi")
threshold = st.slider(
    "Threshold klasifikasi",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05,
    help=(
        "Pasien dianggap berisiko jika probabilitas stroke di atas nilai ini. "
        "Menurunkan threshold akan menangkap lebih banyak kasus stroke, "
        "tetapi juga menambah false alarm."
    ),
)

if st.button("Prediksi", type="primary", use_container_width=True):
    input_df = pd.DataFrame([{
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": residence_type,
        "avg_glucose_level": avg_glucose_level,
        "bmi": None if bmi_unknown else bmi,
        "smoking_status": smoking_status,
    }])

    try:
        proba = float(model.predict_proba(input_df)[0, 1])
    except Exception as e:
        st.error(f"Gagal melakukan prediksi: {e}")
        st.stop()

    st.subheader("Hasil Prediksi")
    st.metric("Probabilitas stroke", f"{proba * 100:.1f}%")
    st.progress(min(max(proba, 0.0), 1.0))

    if proba >= threshold:
        st.warning(
            "Model mengklasifikasikan pasien ini **berisiko stroke** "
            f"(probabilitas {proba:.1%} ≥ threshold {threshold:.2f})."
        )
    else:
        st.success(
            "Model mengklasifikasikan pasien ini **tidak berisiko stroke** "
            f"(probabilitas {proba:.1%} < threshold {threshold:.2f})."
        )

with st.expander("Performa model pada test set"):
    st.markdown(
        """
| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Random Forest (terpilih) | 0.8523 | 0.1976 | 0.66 | 0.3041 |
| XGBoost | 0.8523 | 0.1565 | 0.46 | 0.2335 |
| SVM | 0.7162 | 0.1250 | 0.80 | 0.2162 |
        """
    )
    st.caption(
        "Dataset sangat tidak seimbang (sekitar 4,9% pasien stroke), "
        "sehingga F1-score rendah adalah hal yang wajar pada kasus ini."
    )

st.info(
    "⚠️ Aplikasi ini hanya untuk tujuan edukasi dan **bukan alat diagnosis medis**. "
    "Konsultasikan kondisi kesehatan Anda dengan tenaga medis profesional."
)

import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "best_model.pkl"

# Label tampilan (Bahasa Indonesia) -> nilai asli yang dipakai saat training
GENDER_OPTIONS = {"Laki-laki": "Male", "Perempuan": "Female", "Lainnya": "Other"}
MARRIED_OPTIONS = {"Sudah menikah": "Yes", "Belum menikah": "No"}
WORK_OPTIONS = {
    "Pegawai swasta": "Private",
    "Wiraswasta": "Self-employed",
    "Pegawai negeri": "Govt_job",
    "Anak-anak": "children",
    "Belum pernah bekerja": "Never_worked",
}
RESIDENCE_OPTIONS = {"Perkotaan": "Urban", "Pedesaan": "Rural"}
SMOKING_OPTIONS = {
    "Tidak pernah merokok": "never smoked",
    "Mantan perokok": "formerly smoked",
    "Perokok aktif": "smokes",
    "Tidak diketahui": "Unknown",
}
YES_NO_OPTIONS = {"Tidak": 0, "Ya": 1}

# Nilai metrik dari hasil evaluasi di notebook (test set)
TEST_METRICS = {
    "Accuracy": 0.8523,
    "Precision": 0.1565,
    "Recall": 0.46,
    "F1-score": 0.2335,
}


st.set_page_config(page_title="Prediksi Risiko Stroke", page_icon="🩺", layout="centered")


@st.cache_resource
def load_model(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def build_input_frame(values: dict) -> pd.DataFrame:
    """Susun input dengan kolom dan urutan yang sama seperti data training."""
    return pd.DataFrame([{
        "gender": GENDER_OPTIONS[values["gender"]],
        "age": values["age"],
        "hypertension": YES_NO_OPTIONS[values["hypertension"]],
        "heart_disease": YES_NO_OPTIONS[values["heart_disease"]],
        "ever_married": MARRIED_OPTIONS[values["ever_married"]],
        "work_type": WORK_OPTIONS[values["work_type"]],
        "Residence_type": RESIDENCE_OPTIONS[values["residence"]],
        "avg_glucose_level": values["glucose"],
        # None akan diisi median oleh imputer di dalam pipeline
        "bmi": None if values["bmi_unknown"] else values["bmi"],
        "smoking_status": SMOKING_OPTIONS[values["smoking_status"]],
    }])


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Tentang model")
    st.write("Model: **XGBoost** (sudah di-tuning dengan GridSearchCV).")
    st.write("Skor pada test set:")
    st.table(pd.DataFrame.from_dict(TEST_METRICS, orient="index", columns=["Skor"]).round(4))
    st.caption(
        "Data stroke sangat tidak seimbang, sehingga accuracy saja tidak cukup "
        "untuk menilai model. Perhatikan juga recall dan F1-score."
    )


# ---------- Halaman utama ----------
st.title("🩺 Prediksi Risiko Stroke")
st.warning(
    "Aplikasi ini hanya untuk tujuan edukasi dan **bukan pengganti diagnosis dokter**. "
    "Konsultasikan kondisi kesehatan Anda ke tenaga medis."
)

try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    st.error(f"File model tidak ditemukan: `{MODEL_PATH.name}`. Letakkan di folder yang sama dengan `app.py`.")
    st.stop()

with st.form("form_prediksi"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Jenis kelamin", list(GENDER_OPTIONS.keys()))
        age = st.number_input(
            "Usia (tahun)", min_value=0.0, max_value=120.0, value=45.0, step=1.0,
            help="Data training berkisar 0,08 sampai 82 tahun.",
        )
        hypertension = st.selectbox("Riwayat hipertensi", list(YES_NO_OPTIONS.keys()))
        heart_disease = st.selectbox("Riwayat penyakit jantung", list(YES_NO_OPTIONS.keys()))
        ever_married = st.selectbox("Status pernikahan", list(MARRIED_OPTIONS.keys()))

    with col2:
        work_type = st.selectbox("Jenis pekerjaan", list(WORK_OPTIONS.keys()))
        residence = st.selectbox("Tipe tempat tinggal", list(RESIDENCE_OPTIONS.keys()))
        glucose = st.number_input(
            "Rata-rata kadar glukosa (mg/dL)", min_value=0.0, max_value=400.0, value=100.0, step=1.0,
            help="Data training berkisar 55 sampai 272 mg/dL.",
        )
        bmi_unknown = st.checkbox("BMI tidak diketahui")
        bmi = st.number_input(
            "BMI", min_value=10.0, max_value=100.0, value=28.0, step=0.1,
            disabled=bmi_unknown,
        )
        smoking_status = st.selectbox("Status merokok", list(SMOKING_OPTIONS.keys()))

    submitted = st.form_submit_button("Prediksi", type="primary", width="stretch")

if submitted:
    values = {
        "gender": gender, "age": age, "hypertension": hypertension,
        "heart_disease": heart_disease, "ever_married": ever_married,
        "work_type": work_type, "residence": residence, "glucose": glucose,
        "bmi": bmi, "bmi_unknown": bmi_unknown, "smoking_status": smoking_status,
    }
    input_df = build_input_frame(values)

    prediction = model.predict(input_df)[0]
    probability = float(model.predict_proba(input_df)[0][1])

    st.divider()
    st.subheader("Hasil prediksi")

    if prediction == 1:
        st.error("Model memprediksi pasien **berisiko stroke**.")
    else:
        st.success("Model memprediksi pasien **tidak berisiko stroke**.")

    st.write(f"Probabilitas stroke menurut model: **{probability:.1%}**")
    st.progress(min(max(probability, 0.0), 1.0))
    st.caption(
        "Probabilitas ini bukan peluang sebenarnya. Model dilatih dengan pembobotan kelas "
        "agar pasien stroke tidak terabaikan, sehingga nilainya cenderung lebih tinggi "
        "dari kenyataan. Gunakan hanya sebagai perbandingan relatif antar-input."
    )

    with st.expander("Lihat data yang dikirim ke model"):
        st.dataframe(input_df, hide_index=True)
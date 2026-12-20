# Prediksi Risiko Stroke

Aplikasi web sederhana berbasis Streamlit untuk memperkirakan risiko stroke pasien berdasarkan data demografi, riwayat kesehatan, dan gaya hidup. Model dilatih dengan tiga algoritma (Random Forest, XGBoost, dan SVM) dan dipilih yang terbaik berdasarkan F1-score.

> ⚠️ Aplikasi ini untuk tujuan edukasi dan **bukan alat diagnosis medis**.

## Struktur Folder

```
.
├── app.py                          # Aplikasi Streamlit
├── best_model.pkl                  # Model terbaik hasil training (pipeline preprocessing + model)
├── requirements.txt                # Daftar dependensi Python
├── README.md
└── stroke_prediction_v2.ipynb      # Notebook EDA, preprocessing, training, dan tuning
```

## Dataset

Dataset yang digunakan adalah [Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) dari Kaggle, dengan 5.110 baris dan 12 kolom.

Kolom target `stroke` hanya bernilai positif pada sekitar 4,9% data (rasio sekitar 19,5 : 1), sehingga data tergolong sangat tidak seimbang. Kolom `bmi` memiliki 201 nilai kosong, yang ditangani dengan imputasi median di dalam pipeline.

## Alur Kerja Notebook

1. **EDA**: memeriksa distribusi target, missing value, dan hubungan antar fitur.
2. **Preprocessing**: imputasi median untuk `bmi`, standardisasi fitur numerik, dan one-hot encoding untuk fitur kategorikal. Semuanya dibungkus dalam `Pipeline` bersama model.
3. **Training dan tuning**: `GridSearchCV` dengan 5-fold stratified cross-validation, dioptimalkan menggunakan F1-score. Ketidakseimbangan kelas ditangani dengan `class_weight` (Random Forest dan SVM) dan `scale_pos_weight` (XGBoost).
4. **Komparasi**: ketiga model dievaluasi pada test set yang sama.
5. **Penyimpanan**: model terbaik disimpan ke `best_model.pkl`.

## Hasil Model pada Test Set

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| **Random Forest (terpilih)** | 0.8523 | 0.1976 | 0.66 | **0.3041** |
| XGBoost | 0.8523 | 0.1565 | 0.46 | 0.2335 |
| SVM | 0.7162 | 0.1250 | 0.80 | 0.2162 |

F1-score di kisaran 0,2 sampai 0,3 adalah hal yang wajar untuk dataset ini, karena fitur yang tersedia memiliki sinyal yang lemah terhadap stroke dan jumlah kasus positif yang sedikit.

## Fitur Input

| Fitur | Tipe | Keterangan |
|---|---|---|
| `gender` | Kategorikal | Female, Male, Other |
| `age` | Numerik | Usia dalam tahun |
| `hypertension` | Biner | 0 = tidak, 1 = ya |
| `heart_disease` | Biner | 0 = tidak, 1 = ya |
| `ever_married` | Kategorikal | Yes, No |
| `work_type` | Kategorikal | Private, Self-employed, Govt_job, children, Never_worked |
| `Residence_type` | Kategorikal | Urban, Rural |
| `avg_glucose_level` | Numerik | Rata-rata kadar glukosa |
| `bmi` | Numerik | Body Mass Index (boleh kosong) |
| `smoking_status` | Kategorikal | never smoked, formerly smoked, smokes, Unknown |

## Cara Menjalankan

### 1. Siapkan environment

Disarankan menggunakan Python 3.10 sampai 3.12.

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install dependensi

```bash
pip install -r requirements.txt
```

### 3. Pastikan `best_model.pkl` tersedia

Letakkan file `best_model.pkl` di folder yang sama dengan `app.py`. File ini dihasilkan dari notebook, dan bisa didapat dengan menjalankan seluruh cell notebook di Google Colab, lalu mengunduh file yang dihasilkan.

### 4. Jalankan aplikasi

```bash
streamlit run app.py
```

Aplikasi akan terbuka otomatis di browser, biasanya di `http://localhost:8501`.

## Catatan Penting

- **Versi scikit-learn harus sama** dengan versi saat training. Pickle pipeline sklearn tidak selalu bisa dibaca oleh versi yang berbeda. Jika muncul error saat memuat model, cek versi di Colab dengan `import sklearn; print(sklearn.__version__)`, lalu sesuaikan `scikit-learn` di `requirements.txt`.
- **Threshold** default adalah 0,5. Pada data yang tidak seimbang, threshold yang lebih rendah sering menangkap lebih banyak kasus stroke, dengan konsekuensi lebih banyak false alarm. Nilainya bisa diatur langsung di aplikasi.
- Jika `best_model.pkl` tidak ditemukan, aplikasi akan menampilkan pesan error dan tidak berjalan.

## Lisensi dan Sumber Data

Dataset berasal dari Kaggle (`fedesoriano/stroke-prediction-dataset`). Periksa lisensi dataset di halaman Kaggle sebelum digunakan untuk keperluan lain.

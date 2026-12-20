# Prediksi Risiko Stroke (Streamlit)

Aplikasi web sederhana untuk memprediksi risiko stroke menggunakan model XGBoost terbaik dari notebook `stroke_prediction_v2.ipynb`.

## Isi folder

```
streamlit_app/
├── app.py              # Aplikasi Streamlit
├── best_model.pkl      # Pipeline (preprocessing + XGBoost) hasil training
├── requirements.txt    # Versi library yang dikunci
└── README.md
```

## Cara menjalankan

1. Buat dan aktifkan virtual environment (disarankan):

   ```bash
   python -m venv venv
   source venv/bin/activate        # Linux/macOS
   venv\Scripts\activate           # Windows
   ```

2. Install dependensi:

   ```bash
   pip install -r requirements.txt
   ```

3. Jalankan aplikasi:

   ```bash
   streamlit run app.py
   ```

4. Buka alamat yang muncul di terminal (biasanya `http://localhost:8501`).

## Catatan penting

- **Versi library harus sama.** File `best_model.pkl` menyimpan objek scikit-learn dan XGBoost. Jika versinya berbeda dengan saat model dibuat, pemuatan bisa gagal atau hasilnya bisa berbeda. Karena itu semua versi sudah dikunci di `requirements.txt`.
- **Jika model dibuat ulang di Google Colab**, versi library di Colab bisa berbeda. Cek dengan perintah berikut di Colab:

  ```python
  import sklearn, xgboost, pandas, numpy
  print(sklearn.__version__, xgboost.__version__, pandas.__version__, numpy.__version__)
  ```

  Lalu sesuaikan `requirements.txt` dengan hasilnya.

- **Input model harus berupa data mentah** dengan kolom yang sama seperti dataset asli (tanpa `id` dan `stroke`). Preprocessing sudah ada di dalam pipeline, jadi tidak perlu dilakukan manual.
- **Probabilitas bukan peluang sebenarnya.** Model dilatih dengan pembobotan kelas karena data sangat tidak seimbang (sekitar 4,9% pasien stroke). Akibatnya probabilitas cenderung lebih tinggi dari kenyataan.
- **Performa model masih terbatas.** Pada test set, F1-score sekitar 0,23 dan precision sekitar 0,16. Model ini cocok sebagai bahan belajar, bukan alat diagnosis.
- Aplikasi ini hanya untuk tujuan edukasi dan tidak menggantikan diagnosis dokter.

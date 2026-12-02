# Paket proyek prediksi kekambuhan kanker tiroid

## Isi
- `Proyek_Prediksi_Kekambuhan_Tiroid.ipynb` — notebook Google Colab.
- `dataset_thyroid.csv` — dataset yang digunakan.
- `app.py` — aplikasi demo Streamlit.
- `requirements.txt` — dependensi deployment.

## Menjalankan di Google Colab
1. Upload file `.ipynb` ke Google Colab.
2. Jalankan sel dari atas ke bawah.
3. Saat diminta, upload `dataset_thyroid.csv`.
4. Catat tabel perbandingan metrik dan hasil model terbaik.
5. Unduh `best_thyroid_pipeline.joblib` dan `feature_schema.json` dari sel terakhir.

## Menjalankan aplikasi Streamlit
1. Letakkan `app.py`, `best_thyroid_pipeline.joblib`, dan `feature_schema.json` dalam satu folder.
2. Install dependensi: `pip install -r requirements.txt`
3. Jalankan: `streamlit run app.py`

Catatan: aplikasi hanya dapat dijalankan setelah dua artefak model dibuat dari notebook.
Model ini untuk pembelajaran, bukan diagnosis atau rekomendasi medis.

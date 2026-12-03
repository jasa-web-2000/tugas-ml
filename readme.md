# Dokumentasi Parameter Dataset Prediksi Kekambuhan Kanker Tiroid

## 1. Deskripsi

Proyek ini menggunakan Machine Learning untuk melakukan klasifikasi kekambuhan kanker tiroid (*Thyroid Cancer Recurrence Prediction*).

Model yang digunakan:
1. K-Nearest Neighbor (KNN)
2. Decision Tree
3. Gaussian Naive Bayes

Target prediksi adalah `Recurred`, yaitu status kekambuhan kanker tiroid pada pasien.

## 2. Penjelasan Parameter

Dataset memiliki 11 parameter input yang menggambarkan karakteristik pasien, kondisi tiroid, riwayat kesehatan, dan kondisi penyakit.

| No. | Parameter | Deskripsi | Jenis Data |
|---|---|---|---|
| 1 | Age | Usia pasien dalam tahun. | Numerik |
| 2 | Gender | Jenis kelamin pasien, yaitu Male atau Female. | Kategorikal |
| 3 | Thyroid Function | Kondisi fungsi kelenjar tiroid pasien. | Kategorikal |
| 4 | Adenopathy | Menunjukkan ada atau tidaknya limfadenopati (kelainan atau pembesaran kelenjar getah bening). | Kategorikal |
| 5 | Smoking | Menunjukkan apakah pasien memiliki kebiasaan merokok. | Kategorikal |
| 6 | Pathology | Jenis atau klasifikasi patologis kanker tiroid. | Kategorikal |
| 7 | Hx Smoking | Menunjukkan riwayat merokok pasien. | Kategorikal |
| 8 | Hx Radiotherapy | Menunjukkan riwayat pasien menjalani radioterapi. | Kategorikal |
| 9 | Risk | Kategori risiko kanker berdasarkan penilaian dalam dataset. | Kategorikal |
| 10 | Stage | Stadium kanker tiroid pasien. | Kategorikal |
| 11 | Response | Respons pasien setelah menjalani pengobatan. | Kategorikal |

## 3. Detail Nilai Parameter

### 3.1 Age (Usia)
Menunjukkan usia pasien dalam satuan tahun.

Contoh:
- 17: Pasien berusia 17 tahun.
- 35: Pasien berusia 35 tahun.
- 60: Pasien berusia 60 tahun.

### 3.2 Gender (Jenis Kelamin)
Menunjukkan jenis kelamin pasien.

| Nilai | Keterangan |
|---|---|
| Male | Laki-laki |
| Female | Perempuan |

### 3.3 Thyroid Function (Fungsi Tiroid)
Menunjukkan kondisi fungsi kelenjar tiroid pasien.

| Nilai | Keterangan |
|---|---|
| Euthyroid | Fungsi tiroid normal |
| Clinical Hyperthyroidism | Hipertiroidisme klinis |
| Clinical Hypothyroidism | Hipotiroidisme klinis |
| Subclinical Hyperthyroidism | Hipertiroidisme subklinis |
| Subclinical Hypothyroidism | Hipotiroidisme subklinis |

### 3.4 Adenopathy (Limfadenopati)
Menunjukkan ada atau tidaknya limfadenopati pada pasien.

| Nilai | Keterangan |
|---|---|
| Yes | Terdapat limfadenopati |
| No | Tidak terdapat limfadenopati |

### 3.5 Smoking (Merokok)
Menunjukkan kebiasaan merokok pasien.

| Nilai | Keterangan |
|---|---|
| Yes | Pasien merokok |
| No | Pasien tidak merokok |

### 3.6 Pathology (Patologi)
Menunjukkan jenis kanker berdasarkan klasifikasi patologis.

| Nilai | Keterangan |
|---|---|
| Papillary | Karsinoma papiler |
| Micropapillary | Varian papiler berukuran sangat kecil |
| Follicular | Karsinoma folikular |
| Hurthle Cell | Karsinoma sel Hürthle |
| Medullary | Karsinoma meduler |
| Anaplastic | Karsinoma anaplastik |

### 3.7 Hx Smoking (Riwayat Merokok)
Menunjukkan apakah pasien memiliki riwayat merokok sebelumnya.

| Nilai | Keterangan |
|---|---|
| Yes | Memiliki riwayat merokok |
| No | Tidak memiliki riwayat merokok |

### 3.8 Hx Radiotherapy (Riwayat Radioterapi)
Menunjukkan apakah pasien pernah menjalani pengobatan radioterapi.

| Nilai | Keterangan |
|---|---|
| Yes | Pernah menjalani radioterapi |
| No | Tidak pernah menjalani radioterapi |

### 3.9 Risk (Faktor Risiko)
Menunjukkan kategori risiko pasien berdasarkan penilaian yang tercatat dalam dataset.

| Nilai | Keterangan |
|---|---|
| Low | Risiko rendah |
| Intermediate | Risiko menengah |
| High | Risiko tinggi |

### 3.10 Stage (Stadium)
Menunjukkan stadium kanker tiroid pasien.

| Nilai | Keterangan |
|---|---|
| I | Stadium 1 |
| II | Stadium 2 |
| III | Stadium 3 |
| IVA | Stadium 4A |
| IVB | Stadium 4B |

Kategori stadium yang tersedia mengikuti nilai pada dataset.

### 3.11 Response (Respons Terapi)
Menunjukkan respons pasien setelah menjalani pengobatan.

| Nilai | Keterangan |
|---|---|
| Excellent | Respons sangat baik |
| Indeterminate | Respons belum dapat ditentukan |
| Biochemical Incomplete | Masih terdapat indikasi biokimia penyakit |
| Structural Incomplete | Masih terdapat bukti struktural penyakit |
| Complete | Respons lengkap |

## 4. Target Klasifikasi

Target yang digunakan adalah `Recurred`.

Parameter ini menunjukkan apakah pasien mengalami kekambuhan kanker tiroid.

| Nilai | Keterangan |
|---|---|
| 0 / No | Tidak mengalami kekambuhan |
| 1 / Yes | Mengalami kekambuhan |

Model akan mempelajari pola dari fitur pasien untuk mengklasifikasikan status kekambuhan tersebut.

## 5. Pembagian Fitur dan Target

Untuk eksperimen prediksi kekambuhan sebelum hasil terapi diketahui, pembagian variabel yang digunakan adalah:

**Fitur (X):**
- Age
- Gender
- Thyroid Function
- Adenopathy
- Smoking
- Pathology
- Hx Smoking
- Hx Radiotherapy
- Risk
- Stage

**Target (y):**
- Recurred

**Parameter yang dikeluarkan:**

`Response` tidak digunakan sebagai fitur dalam skenario prediksi sebelum hasil terapi diketahui karena nilainya diperoleh setelah pasien menjalani pengobatan. Penggunaannya dapat menyebabkan *data leakage*.

## 6. Tahapan Preprocessing

Sebelum digunakan dalam proses pelatihan model, data melalui tahapan preprocessing berikut:

1. Membersihkan nama kolom dan data yang tidak valid.
2. Mengubah target `Recurred` menjadi nilai numerik 0 dan 1.
3. Memeriksa dan menangani missing value.
4. Menghapus data duplikat.
5. Melakukan pemisahan data training dan testing.
6. Melakukan imputasi nilai kosong.
7. Melakukan StandardScaler pada fitur numerik.
8. Melakukan One-Hot Encoding pada fitur kategorikal.

## 7. Algoritma yang Digunakan

### K-Nearest Neighbor (KNN)
Mengklasifikasikan data berdasarkan kedekatan dengan sejumlah tetangga terdekat.

### Decision Tree
Mengklasifikasikan data menggunakan struktur pohon keputusan berdasarkan aturan pemisahan fitur.

### Gaussian Naive Bayes
Mengklasifikasikan data menggunakan Teorema Bayes dengan asumsi distribusi Gaussian untuk fitur numerik.

## 8. Catatan

- Dokumentasi ini menjelaskan parameter yang digunakan pada aplikasi.
- Arti kategori dan ketersediaan nilai harus disesuaikan dengan data asli.
- Hasil prediksi merupakan keluaran eksperimen Machine Learning, bukan diagnosis medis.
- Model tidak boleh digunakan sebagai pengganti pemeriksaan atau keputusan tenaga medis.
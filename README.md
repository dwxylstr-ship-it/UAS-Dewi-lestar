# Heart Disease Classification — UAS Machine Learning

**Nama:** Dewi Lestari  
**NIM:** 241011402604  
**Kode kelas:** 05TPLK004 (pastikan sesuai kelas UAS)  
**Dataset:** Heart Disease (Cleveland) — UCI ML Repository  
**Jenis masalah:** klasifikasi biner (penyakit jantung)

Aplikasi Streamlit untuk menjalankan alur eksplorasi dataset, preprocessing, pemodelan, evaluasi, dan simulasi prediksi. Aplikasi ini dibuat untuk pembelajaran dan bukan alat diagnosis medis.

## Struktur project

| File | Kegunaan |
|---|---|
| `app.py` | Halaman utama dan antarmuka Streamlit |
| `ml.py` | Pipeline preprocessing, pelatihan, validasi dan evaluasi |
| `heart.csv` | Dataset Cleveland asli dengan nama kolom |
| `requirements.txt` | Dependensi Python untuk deployment |
| `.streamlit/config.toml` | Tema aplikasi (opsional) |
| `README.md` | Dokumentasi proyek |
| `test_project.py` | Pengujian pemuatan, pembagian data, dan prediksi |
| `FORMAT_JAWABAN_UAS.txt` | Format identitas untuk pengumpulan setelah deploy |

## Cara deploy gratis ke Streamlit Community Cloud

1. Ekstrak file ZIP terlebih dahulu.
2. Login ke [GitHub](https://github.com/) dan klik **New repository**.
3. Nama repository misalnya `UAS-Dewi-lestar`, pilih **Public**, lalu klik **Create repository**.
4. Pilih **uploading an existing file** (atau **Add file → Upload files**). Unggah seluruh isi folder hasil ekstrak, khususnya `app.py`, `ml.py`, `heart.csv`, `requirements.txt`, dan `README.md`, langsung di root repository. Jangan unggah ZIP saja. Folder `.streamlit` dapat diunggah juga agar warna tema sesuai.
5. Klik **Commit changes**.
6. Buka [Streamlit Community Cloud](https://share.streamlit.io/), masuk dengan akun GitHub dan sambungkan repository bila diminta.
7. Pilih **Create app** → **Yup, I have an app**. Pilih repository yang baru dibuat, branch `main`, dan Main file path `app.py`. Pada Advanced settings pilih Python 3.12 bila tersedia. Pilih URL aplikasi yang masih tersedia bila ingin mengubahnya.
8. Klik **Deploy** dan tunggu hingga aplikasi berhasil berjalan.
9. Salin URL aplikasi berakhiran `.streamlit.app` ke format jawaban UAS. Periksa kode kelas sebelum mengumpulkan.

Panduan resmi: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Menjalankan di laptop (opsional)

Pastikan Python 3.12 terpasang. Buka terminal di folder project, kemudian jalankan:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Untuk pengujian:

```bash
python test_project.py
```

## Dataset dan tahapan metode

Data Cleveland berisi 303 observasi, 13 fitur, dan 1 target asli (`num`).
Target biner dibentuk dari 0 = tidak ada penyakit jantung dalam label dataset,
1–4 = ada penyakit jantung. Terdapat 164 label negatif dan 139 label positif.
Enam nilai kosong ditemukan (4 pada `ca`, 2 pada `thal`).

- EDA: statistik deskriptif, pratinjau data, missing value, distribusi kelas, histogram fitur, kategori per kelas, korelasi.
- Preprocessing: duplikasi persis dikeluarkan; imputasi median/modus, standardisasi, one-hot encoding. Semua transformasi di-fit oleh pipeline hanya pada bagian latih, termasuk di setiap fold.
- Split default: 80:20 dengan stratifikasi dan random state 42.
- Model: Logistic Regression, Decision Tree (max_depth=4), Random Forest (150 pohon, min_samples_leaf=2), serta DummyClassifier sebagai pembanding mayoritas.
- Model rekomendasi dipilih berdasarkan F1 rata-rata 5-fold CV pada data latih. Data uji tidak digunakan untuk menentukan model rekomendasi.
- Evaluasi: accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, kurva ROC, classification report.
- Simulasi: masukkan 13 fitur dengan kategori asli UCI; model menghasilkan kelas dan skor kelas positif.
- Keterbatasan: data historis kecil; hasil dari satu split dapat berubah. Skor model tidak dikalibrasi untuk keputusan klinis dan tidak boleh dianggap sebagai diagnosis.

## Hasil pengujian default (split 80:20)

Hasil dihitung menggunakan Python 3.12 dan scikit-learn 1.8.0. Aplikasi menghitung ulang metrik sesuai pembagian data yang dipilih.

| Model | CV F1 (latih) | Accuracy uji | Precision uji | Recall uji | F1 uji | ROC-AUC uji |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (mayoritas) | 0,0000 | 0,5410 | 0,0000 | 0,0000 | 0,0000 | 0,5000 |
| Logistic Regression | 0,8254 | 0,8689 | 0,8125 | 0,9286 | 0,8667 | 0,9578 |
| Decision Tree | 0,6723 | 0,7869 | 0,7419 | 0,8214 | 0,7797 | 0,8598 |
| Random Forest | 0,7816 | 0,9016 | 0,8438 | 0,9643 | 0,9000 | 0,9416 |

Logistic Regression dipilih karena memiliki CV F1 tertinggi pada data latih. Random Forest memperoleh akurasi uji tertinggi pada split ini, tetapi metrik uji tidak dipakai untuk mengganti model terpilih. Dengan 61 data uji, hasil belum cukup untuk menyimpulkan kemampuan generalisasi pada populasi lain.

## Kamus fitur

| Fitur | Keterangan |
|---|---|
| age | Usia (tahun) |
| sex | 0 perempuan, 1 laki-laki |
| cp | 1 typical angina, 2 atypical angina, 3 non-anginal pain, 4 asymptomatic |
| trestbps | Tekanan darah saat istirahat (mmHg) |
| chol | Kolesterol serum (mg/dL) |
| fbs | Gula darah puasa >120 mg/dL (0 tidak, 1 ya) |
| restecg | ECG istirahat: 0 normal, 1 abnormalitas ST-T, 2 hipertrofi ventrikel kiri |
| thalach | Denyut jantung maksimum |
| exang | Angina akibat aktivitas: 0 tidak, 1 ya |
| oldpeak | Depresi ST akibat aktivitas dibanding saat istirahat |
| slope | 1 upsloping, 2 flat, 3 downsloping |
| ca | Jumlah pembuluh utama (0–3) |
| thal | 3 normal, 6 fixed defect, 7 reversible defect |
| num | Label asli (0–4), dibinerkan saat preprocessing |

## Sumber dan lisensi dataset

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X.

- Dataset: https://archive.ics.uci.edu/dataset/45/heart+disease
- Data mentah Cleveland: https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data
- Lisensi: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Perubahan pada file CSV: penambahan header kolom dan representasi nilai kosong dari tanda tanya menjadi sel kosong. Nilai target asli dan seluruh observasi dipertahankan.

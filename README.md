# WaterQuality

Aplikasi demonstrasi machine learning untuk mengklasifikasikan sampel air berdasarkan pola pada dataset **Water Potability**.

> **Penting:** aplikasi ini bukan alat uji laboratorium dan bukan sertifikasi kelayakan air minum. Prediksi hanya menunjukkan kemiripan dengan label pada dataset. Gunakan pengujian laboratorium resmi untuk keputusan terkait air minum.

## Tentang proyek

WaterQuality merupakan proyek akhir Machine Learning, Program Studi Informatika, Universitas Bengkulu. Proyek ini membandingkan baseline dengan Decision Tree dan Random Forest, lalu menyajikan model terpilih melalui aplikasi Streamlit.

### Fitur aplikasi

- Memasukkan sembilan parameter sampel air.
- Menandai pH, sulfat, atau trihalometana sebagai tidak diketahui; model mengisi nilai kosong dengan median data latih.
- Melihat probabilitas kelas 1, status prediksi, dan penjelasan perkiraan pengaruh fitur.
- Melihat peringatan jika nilai input berada di luar rentang data latih.

## Menjalankan aplikasi

Jalankan perintah dari folder yang berisi `app.py`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Setelah aplikasi berjalan, buka URL lokal yang ditampilkan Streamlit, biasanya <http://localhost:8501>.

`model.joblib` sudah disertakan. Jika model tidak dapat dimuat karena perbedaan versi scikit-learn, aktifkan environment proyek, jalankan semua sel pada `WaterQuality_Notebook.ipynb` untuk membuat ulang model, lalu jalankan aplikasi kembali.

### Panduan menggunakan aplikasi

1. Pada panel **Input parameter**, pilih contoh nilai atau masukkan nilai pengukuran untuk sembilan parameter air.
2. Jika pH, sulfat, atau trihalometana tidak tersedia, centang pilihan **tidak diketahui** untuk parameter tersebut.
3. Tekan **Klasifikasikan** untuk melihat hasil.
4. Tinjau status prediksi, probabilitas kelas 1, dan grafik perkiraan kontribusi parameter. Nilai di luar rentang data latih atau parameter yang tidak diketahui akan disertai peringatan.
5. Gunakan hasil hanya sebagai demonstrasi klasifikasi dataset. Jangan gunakan sebagai pengganti uji laboratorium atau keputusan keamanan air minum.

## Dataset dan evaluasi

Dataset publik Water Potability berisi 3.276 sampel, sembilan fitur, dan target `Potability`. Pada dataset ini terdapat 1.998 sampel berlabel kelas 0 (61%) dan 1.278 sampel berlabel kelas 1 (39%). Nilai kosong terdapat pada pH (491), sulfat (781), dan trihalometana (162).

Evaluasi menggunakan split stratified 80:20 dengan `random_state=42`. Imputasi median dilakukan di dalam pipeline setelah split. Ringkasan hasil data uji:

| Model | Accuracy | Macro F1 | Precision kelas 1 | Recall kelas 1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline (kelas mayoritas) | 0,610 | 0,379 | 0,000 | 0,000 | 0,500 |
| Decision Tree (Desain A) | 0,608 | 0,569 | 0,498 | 0,395 | 0,609 |
| **Random Forest (Desain A, dipilih)** | **0,642** | **0,609** | **0,550** | **0,453** | **0,654** |
| Decision Tree (Desain B) | 0,608 | 0,569 | 0,498 | 0,395 | 0,610 |
| Random Forest (Desain B) | 0,636 | 0,601 | 0,541 | 0,438 | 0,653 |

Model terpilih hanya sedikit lebih baik daripada baseline. Recall kelas 1 sebesar 0,453 berarti model masih melewatkan banyak sampel kelas 1; hasil ini tidak cukup untuk menyimpulkan keamanan air.

## Struktur proyek

| File | Keterangan |
|---|---|
| `app.py` | Antarmuka klasifikasi berbasis Streamlit |
| `model.joblib` | Model Random Forest terpilih beserta metadata |
| `waterquality_utils.py` | Fitur turunan, penjelasan occlusion, dan pemeriksaan rentang |
| `WaterQuality_Notebook.ipynb` | EDA, preprocessing, eksperimen, evaluasi, dan analisis kesalahan |
| `water_potability.csv` | Dataset yang digunakan |
| `hasil_eksperimen.csv` | Ringkasan hasil eksperimen |
| `requirements.txt` | Dependensi Python |

## Tim dan pembagian tugas

| Nama | NPM | Peran |
|---|---|---|
| Ahmad Febriyan | G1A024005 | Data dan perumusan masalah |
| Muhammad Fikran Al Farizi | G1A024025 | Pemodelan dan evaluasi |
| Yudhistira Rizky Ramadhan | G1A024079 | Produk, integrasi, dan pengguna |

### Rincian penugasan

- **Ahmad Febriyan — Data dan Masalah**
  - Merumuskan masalah, asumsi awal, dan kebutuhan data.
  - Menelaah skema dataset dan target; melakukan EDA distribusi kelas, nilai kosong, sebaran fitur, outlier, dan korelasi.
  - Menyiapkan pemisahan data latih-uji dan preprocessing agar statistik imputasi dipelajari dari data latih.
  - Mendokumentasikan karakteristik data serta keterbatasannya.
- **Muhammad Fikran Al Farizi — Model dan Evaluasi**
  - Menyiapkan baseline kelas mayoritas dan eksperimen Decision Tree serta Random Forest pada Desain A/B.
  - Melakukan pencarian parameter dengan validasi silang pada data latih dan membandingkan metrik pada data uji.
  - Menganalisis confusion matrix, false positive, false negative, dan performa per kelas.
  - Menyusun dasar pemilihan Random Forest Desain A berdasarkan hasil evaluasi, bukan akurasi saja.
- **Yudhistira Rizky Ramadhan — Produk dan Pengguna**
  - Membangun antarmuka Streamlit dan mengintegrasikan model tersimpan.
  - Menyediakan formulir parameter, penanganan input tidak diketahui, hasil probabilitas, penjelasan perkiraan fitur, dan peringatan rentang.
  - Menjalankan simulasi penggunaan bersama dua peserta, mencatat kesulitan memahami probabilitas, dan memperjelas label serta peringatan pada antarmuka.

## Batasan

- Model mempelajari label pada dataset; asal-usul label dan cakupannya memiliki keterbatasan.
- Metrik menunjukkan performa pada satu pembagian data uji dan tidak menjamin hasil pada sampel baru.
- Penjelasan kontribusi fitur bersifat perkiraan, bukan hubungan sebab-akibat.
- Prediksi tidak menggantikan pemeriksaan laboratorium atau standar kesehatan yang berlaku.

## Referensi proyek

- [Repository WaterQuality](https://github.com/ryuichi99/WaterQuality)
- Dataset Water Potability (Kaggle), digunakan untuk eksperimen klasifikasi.

---

Proyek akhir Machine Learning — Informatika, Universitas Bengkulu.

# WaterQuality: Klasifikasi Kondisi Kualitas Air

Project Akhir Machine Learning, Informatika, Universitas Bengkulu.

> Alat klasifikasi berbasis dataset. **Bukan** uji laboratorium dan **bukan** sertifikasi kelayakan minum.

## Isi folder
| File | Fungsi |
|---|---|
| `WaterQuality_Notebook.ipynb` | EDA, preprocessing, baseline, Decision Tree, Random Forest, analisis error, kontribusi |
| `waterquality_utils.py` | Fitur turunan, penjelasan per sampel, cek rentang (dipakai notebook dan aplikasi) |
| `app.py` | Prototipe Streamlit |
| `model.joblib` | Model akhir (Random Forest, Desain A) + metadata |
| `water_potability.csv` | Dataset publik Water Potability (Kaggle), 3.276 baris |
| `hasil_eksperimen.csv` | Tabel metrik semua model |

## Cara menjalankan
```bash
pip install -r requirements.txt
jupyter notebook WaterQuality_Notebook.ipynb   # jalankan semua sel (membuat ulang model.joblib)
streamlit run app.py
```
Jika `model.joblib` gagal dimuat karena beda versi scikit-learn, jalankan ulang notebook sampai sel terakhir.

## Hasil singkat (data uji 20%, stratified, random_state=42)
| Model | Akurasi | Recall kelas 1 | F1 | ROC-AUC |
|---|---|---|---|---|
| Baseline kelas mayoritas | 0,610 | 0,000 | 0,000 | 0,500 |
| Decision Tree | 0,608 | 0,395 | 0,440 | 0,609 |
| **Random Forest (dipilih)** | 0,642 | 0,453 | 0,497 | 0,654 |

Peningkatan atas baseline kecil. Dataset ini sulit dan label tidak dijelaskan asal-usulnya.

## Kontribusi orisinal
Penjelasan per sampel (occlusion), status "Tidak yakin" (probabilitas 0,40-0,60), dan peringatan input di luar rentang data latih.

## Penggunaan AI generatif
Draf awal rancangan, kode, dan dokumen dibantu AI. **Isi lembar ini sebelum dikumpulkan:** apa yang diverifikasi dan diubah oleh anggota.

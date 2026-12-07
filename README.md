# Dashboard Streamlit – Pemetaan Tingkat Rawan Kebakaran Kelurahan di DKI Jakarta

Struktur folder (jangan diubah namanya):

```
app.py                      <- aplikasi utama
requirements.txt            <- daftar library
.streamlit/config.toml      <- tema warna (opsional)
data/
  FP-DM-DATASET-KEBAKARAN.csv   <- dataset mentah
  data_kelurahan_bersih.csv     <- hasil Data Preparation
  data_kelurahan_scaled.csv     <- hasil standarisasi z-score
  hasil_clustering.csv          <- hasil K-Means (K=3) + tingkat rawan
```

Menjalankan di komputer sendiri:

```
pip install -r requirements.txt
streamlit run app.py
```

Yang perlu diubah: baris `SUBJUDUL` di bagian atas `app.py` (isi nomor kelompok dan kelas).

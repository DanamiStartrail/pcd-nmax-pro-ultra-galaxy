# 🧠 Dokumentasi Bobot Model Terlatih (`models/`)

Folder ini menyimpan artefak model hasil pelatihan dari `notebooks/Tubes_PCD_NMAX_uji_normalisasi.ipynb` yang dimuat langsung oleh aplikasi Streamlit (`app.py`) untuk keperluan inferensi (tanpa melakukan pelatihan ulang saat aplikasi dijalankan).

## Daftar Berkas

| Nama Berkas                     | Model                 | Ukuran | Keterangan                                                                                                                                                                                                                                                                                                                                  |
| :------------------------------ | :-------------------- | :----: | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **`model_a.joblib`**            | Model A (PCD Klasik)  | ~14 MB | Bundel kamus (_dictionary_) Python hasil `joblib.dump(...)` yang berisi objek `proto` (`PrototypeClassifier` Skenario 1), `scaler` (`StandardScaler` pada fitur gabungan 516 dimensi $[\sqrt{H_{\text{HSV}}},\ \text{GLCM}]$), `svm` (model `SVC` kernel RBF terbaik Skenario 2), serta `classes` (urutan nama 10 kelas makanan Indonesia). |
| **`model_b_mobilenetv2.keras`** | Model B (MobileNetV2) | ~22 MB | Arsitektur dan bobot hasil _fine-tuning_ **MobileNetV2** (format standar Keras 3) hasil `model_b.save(...)` dengan masukan citra RGB berukuran `224×224` piksel.                                                                                                                                                                            |

## Catatan Teknis Penggunaan

- **Format `.keras`:** Secara internal berkas `model_b_mobilenetv2.keras` berupa arsip ZIP yang membungkus metadata, konfigurasi, dan bobot model. Jangan diekstrak—pastikan ekstensinya tetap `.keras`.
- **Normalisasi Input Model B:** Lapisan `preprocess_input` (penskalakan `[0..255]` ke `[-1..1]`) sudah tertanam di dalam arsitektur `model_b_mobilenetv2.keras`, sehingga inferensi di `src/dl_pipeline.py` cukup melakukan _resize_ ke `224×224` (`cv2.INTER_AREA`), konversi BGR ke RGB, lalu mengirimkan tensor `float32` skala `[0..255]` berukuran `(1, 224, 224, 3)`.
- **Mode Inferensi Cepat:** Model B dimuat dengan `compile=False` dan kedua model dibungkus `@st.cache_resource` di `app.py` agar hanya dimuat sekali ke memori server.
- **Keterkaitan `classes`:** Daftar urutan kelas pada `model_a.joblib` juga otomatis dipakai oleh aplikasi sebagai label kelas untuk memetakan output prediksi Model B.
- **Kompatibilitas `model_a.joblib`:** Kelas `PrototypeClassifier` dan `_TanpaSkala` didaftarkan otomatis ke namespace `__main__` oleh `load_model_a()` di `src/classical_models.py` agar proses `joblib.load()` berjalan tanpa galat saat memuat berkas dari luar notebook.

## Memperbarui / Menghasilkan Ulang Model

Jika ingin melatih ulang atau mengganti bobot model:

1. Jalankan seluruh sel di `notebooks/Tubes_PCD_NMAX_uji_normalisasi.ipynb` hingga sel penyimpanan model di bagian akhir.
2. Letakkan `model_a.joblib` dan `model_b_mobilenetv2.keras` ke dalam folder ini (pastikan ukuran masing-masing berkas tetap di bawah batas **100 MB** GitHub).
3. Pastikan konfigurasi di `src/` tetap identik dengan parameter notebook yang menghasilkan `model_a.joblib`:
    - Praproses: _resize_ `224×224` (`cv2.INTER_AREA`) + _Gaussian Blur_ `5×5` (`use_blur=True`).
    - Segmentasi: `kmeans_grabcut` (K-means Lab $K=3$, bobot $L^*=0{,}5$, bingkai tepi 8%, prior tengah 50%, GrabCut 3 iterasi, morfologi elips `7×7`, filter komponen $\ge 20\%$, isi lubang).
    - Ekstraksi fitur: histogram HSV 3D `8×8×8` (512 bin ter-normalisasi) dan GLCM `GLCM_LEVELS = 32` (`levels = 33`, membuang level `0` piksel latar).

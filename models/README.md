# 🧠 Dokumentasi Bobot Model Terlatih (`models/`)

Folder ini menyimpan artefak model hasil pelatihan dari `notebooks/Tubes_PCD_NMAX.ipynb` yang dimuat langsung oleh aplikasi Streamlit (`app.py`) untuk keperluan inferensi (tanpa melakukan pelatihan ulang saat aplikasi dijalankan).

## Daftar Berkas

| Nama Berkas | Model | Keterangan |
| :--- | :--- | :--- |
| **`model_a.joblib`** | Model A (PCD Klasik) | Bundel kamus (*dictionary*) Python hasil `joblib.dump(...)` yang berisi objek `proto` (`PrototypeClassifier` Skenario 1), `scaler` (`StandardScaler` untuk fitur gabungan HSV + GLCM), `svm` (model `SVC` RBF terbaik Skenario 2), serta `classes` (urutan nama 10 kelas makanan Indonesia). |
| **`model_b_mobilenetv2.keras`** | Model B (MobileNetV2) | Arsitektur dan bobot hasil *fine-tuning* **MobileNetV2** (format standar Keras 3) hasil `model_b.save(...)` dengan masukan citra RGB berukuran `224×224` piksel. |

## Catatan Teknis Penggunaan

- **Format `.keras`:** Secara internal berkas `model_b_mobilenetv2.keras` berupa arsip ZIP yang membungkus `metadata.json`, `config.json`, dan `model.weights.h5`. Jangan diekstrak—cukup pastikan ekstensinya tetap `.keras`.
- **Normalisasi Input Model B:** Lapisan `preprocess_input` sudah tertanam di dalam arsitektur `model_b_mobilenetv2.keras`, sehingga inferensi di `src/dl_pipeline.py` cukup mengirimkan citra RGB `float32` skala `[0..255]` berukuran `(1, 224, 224, 3)`.
- **Mode Inferensi Cepat:** Model B dimuat dengan `compile=False` dan kedua model dibungkus `@st.cache_resource` di `app.py` agar hanya dimuat sekali ke memori server.
- **Keterkaitan `classes`:** Daftar urutan kelas pada `model_a.joblib` juga otomatis dipakai oleh aplikasi sebagai label kelas untuk memetakan output prediksi Model B.
- **Kompatibilitas `model_a.joblib`:** Pastikan kelas `PrototypeClassifier` tersedia di modul utama saat memuat berkas (sudah ditangani otomatis oleh `load_model_a()` di `src/classical_models.py`).

## Memperbarui / Menghasilkan Ulang Model

Jika ingin melatih ulang atau mengganti bobot model:
1. Jalankan seluruh sel di `notebooks/Tubes_PCD_NMAX.ipynb` hingga sel penyimpanan model di bagian akhir.
2. Letakkan `model_a.joblib` dan `model_b_mobilenetv2.keras` ke dalam folder ini (pastikan ukuran masing-masing berkas tetap di bawah batas 100 MB GitHub).
3. Pastikan metode segmentasi dan parameter ekstraksi fitur di `src/` tetap identik dengan konfigurasi notebook yang menghasilkan `model_a.joblib` tersebut.

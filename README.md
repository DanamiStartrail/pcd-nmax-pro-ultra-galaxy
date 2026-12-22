# 🍛 Komparasi Metode Pengolahan Citra Klasik dan Deep Learning dalam Mengenali Jenis Makanan Indonesia di Kantin

<!-- BADGES -->
[![Live Demo](https://img.shields.io/badge/Demo_Aplikasi-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://dant-latihan-aplication-engineer.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6%2B-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Model B](https://img.shields.io/badge/Model_B-MobileNetV2-009688?style=flat-square)](https://keras.io/api/applications/mobilenet/)

Repositori utama Tugas Besar mata kuliah **Pengolahan Citra Digital (IF25-40410)** — Kelas RA, Program Studi Teknik Informatika, Institut Teknologi Sumatera (ITERA). Proyek ini mengomparasikan pendekatan **Pengolahan Citra Klasik (Model A)** dan **Deep Learning (Model B — MobileNetV2)** dalam mengenali jenis makanan Indonesia.

---

## 👥 Anggota Kelompok NMAX (Topik 3)

| No | NIM | Nama Lengkap | Peran |
|:--:|:---:|:-------------|:------|
| 1 | `123140182` | Muhammad Ghama Al Fajri | **Project Lead** |
| 2 | `123140197` | Muhammad Rafiq Ridho | **Data Engineer & Annotator** |
| 3 | `123140184` | Mohd. Musyaffa Alief Athallah | **Computer Vision Engineer** |
| 4 | `123140192` | Abi Sholihan | **Evaluation & QA Analyst** |
| 5 | `124140147` | Mandanta Guru Singa | **Application Engineer** |

---

## 📌 Latar Belakang & Tujuan Proyek

Pengenalan jenis makanan Indonesia secara otomatis memiliki tantangan visual yang khas akibat kemiripan warna bumbu dan kuah (seperti rendang, rawon, gado-gado, dan sate), variasi pencahayaan, serta latar belakang piring yang beragam. Proyek ini bertujuan untuk:
1. Membangun *pipeline* **Pengolahan Citra Digital Klasik (Model A)** berbasis segmentasi warna-morfologi serta ekstraksi fitur warna dan tekstur yang dapat dijelaskan (*interpretable*).
2. Mengevaluasi kontribusi setiap tahapan praproses dan ekstraksi fitur melalui **Studi Ablasi (Ablasi 1–4)**.
3. Membandingkan akurasi klasifikasi dan efisiensi waktu komputasi antara **Model A (PCD Klasik)** dan **Model B (Deep Learning — MobileNetV2)**.
4. Menyediakan antarmuka aplikasi web interaktif berbasis **Streamlit** untuk demonstrasi pengujian citra secara *real-time*.

---

## 📊 Spesifikasi Dataset

- **Sumber Dataset:** Kaggle — `rizkyyk/dataset-food-classification` (Indonesian Food Dataset).
- **Cakupan Kelas:** 10 kelas makanan Indonesia (`ayam_goreng`, `bakso`, `gado_gado`, `gudeg`, `nasi_goreng`, `opor_ayam`, `pempek`, `rawon`, `rendang`, `soto`), dengan mengecualikan 3 kelas makanan Barat (`pizza`, `burger`, `french fries`).
- **Pembagian Data:** Dataset dibagi menjadi himpunan latih (`train`), validasi (`val`), dan uji (`test`) dengan penguncian keacakan (`SEED = 42`) untuk menjaga konsistensi eksperimen.

---

## 🔬 Metodologi & Skenario Eksperimen

Eksperimen lengkap di dalam `notebooks/Tubes_PCD_NMAX.ipynb` mencakup skenario berikut:

1. **Baseline (Klasik Tanpa Segmentasi & Tekstur):**
   - Ekstraksi histogram warna HSV global pada citra utuh tanpa *Gaussian blur*, tanpa segmentasi latar belakang, dan tanpa fitur tekstur GLCM, diklasifikasikan menggunakan pendekatan berbasis jarak Hellinger/Bhattacharyya.
2. **Model A (Pengolahan Citra Klasik — 4 Tahap):**
   - **Tahap 1 (Pra-pemrosesan):** *Resize* citra ke ukuran $224 \times 224$ piksel dan penghalusan derau dengan *Gaussian Blur* ($5 \times 5$) untuk meredam bintik sensor kamera dan kilauan minyak.
   - **Tahap 2 (Segmentasi & Morfologi):** Konversi ruang warna BGR ke HSV, *Otsu thresholding* otomatis pada kanal Saturasi (`S`), serta operasi morfologi *Opening–Closing* menggunakan elemen penstruktur elips $7 \times 7$.
   - **Tahap 3 (Ekstraksi Fitur):**
     - *Fitur Warna:* Histogram warna HSV 3D ter-normalisasi ($8 \times 8 \times 8 = 512$ bin).
     - *Fitur Tekstur:* Gray-Level Co-occurrence Matrix (**GLCM**) terkuantisasi 32 level pada area objek makanan dengan 4 properti (`contrast`, `homogeneity`, `energy`, `correlation`).
   - **Tahap 4 (Klasifikasi):**
     - **Skenario 1:** *Prototype Classifier* (jarak gabungan terboboti antara jarak Bhattacharyya pada histogram HSV dan jarak Euclidean pada fitur GLCM ter-`StandardScaler`).
     - **Skenario 2:** *Support Vector Machine* (**SVM** kernel RBF) pada vektor fitur gabungan $\sqrt{H_{\text{HSV}}}$ dan GLCM ter-`StandardScaler`.
3. **Studi Ablasi (Ablasi 1–4):**
   - Mengukur dampak penghilangan komponen tertentu secara terpisah: tanpa *Gaussian blur*, tanpa segmentasi objek, tanpa fitur warna HSV, dan tanpa fitur tekstur GLCM.
4. **Evaluasi Segmentasi:**
   - Mengukur kualitas masker segmentasi terhadap *ground truth* menggunakan metrik **Intersection over Union (IoU)** dan **Dice Coefficient**.
5. **Model B (Deep Learning — MobileNetV2):**
   - *Transfer learning* dan *fine-tuning* arsitektur **MobileNetV2** (*pretrained* ImageNet) pada citra RGB $224 \times 224$ piksel dengan lapisan pra-pemrosesan tertanam (`preprocess_input`).

---

## 📁 Struktur Repositori

```text
pcd-nmax-pro-ultra-galaxy/
├── .gitignore                      # Aturan pengabaian file sementara & dataset besar
├── README.md                       # Dokumentasi utama proyek Kelompok NMAX
├── requirements.txt                # Daftar pustaka Python untuk aplikasi & notebook
├── app.py                          # Antarmuka utama aplikasi produksi Streamlit
├── hasil_perbandingan.csv          # (Opsional) Tabel ringkasan metrik dari notebook
├── assets/                         # Dokumentasi visual & grafik hasil evaluasi
│   └── confusion_matrix.png        # (Opsional) Grafik confusion matrix perbandingan
├── data/
│   ├── README.md                   # Panduan sumber & struktur folder dataset
│   └── samples/                    # Sampel citra uji untuk demo cepat Streamlit
├── models/
│   ├── README.md                   # Dokumentasi artefak bobot model terlatih
│   ├── model_a.joblib              # Bundel Model A (Prototipe, Scaler, SVM, Kelas)
│   └── model_b_mobilenetv2.keras   # Arsitektur & bobot Model B (MobileNetV2)
├── notebooks/
│   └── Tubes_PCD_NMAX.ipynb        # Jupyter Notebook eksperimen lengkap tim
└── src/
    ├── __init__.py
    ├── preprocessing.py            # Resize 224x224 & Gaussian Blur 5x5
    ├── segmentation.py             # HSV-Otsu & Morfologi Opening-Closing
    ├── feature_extraction.py       # Histogram HSV 3D (512-bin) & 4 fitur GLCM
    ├── classical_models.py         # Inferensi Model A (Skenario 1 & Skenario 2)
    ├── dl_pipeline.py              # Inferensi Model B (MobileNetV2)
    └── evaluation.py               # Perhitungan metrik klasifikasi & IoU/Dice
```

---

## 🚀 Cara Menjalankan Proyek

### A. Menjalankan Aplikasi Demo (Streamlit) Secara Lokal

1. **Kloning repositori:**
   ```bash
   git clone https://github.com/DanamiStartrail/pcd-nmax-pro-ultra-galaxy.git
   cd pcd-nmax-pro-ultra-galaxy
   ```

2. **Buat dan aktifkan *virtual environment*:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate      # Linux / macOS
   # venv\Scripts\activate       # Windows
   ```

3. **Pasang seluruh dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```
   Buka alamat `http://localhost:8501` pada peramban (*browser*).

> **Catatan Live Demo:** Aplikasi juga dapat diakses secara daring melalui tautan berikut (perbarui tautan apabila melakukan *deployment* ulang pada Streamlit Community Cloud):  
> 👉 **[Buka Aplikasi Streamlit Kelompok NMAX](https://dant-latihan-aplication-engineer.streamlit.app/)**

---

### B. Mereproduksi Eksperimen di Jupyter Notebook

1. Unduh dataset dari Kaggle (`rizkyyk/dataset-food-classification`) dan susun struktur direktorinya sesuai panduan pada [data/README.md](data/README.md).
2. Buka berkas `notebooks/Tubes_PCD_NMAX.ipynb` melalui Google Colab (disarankan menggunakan *runtime* GPU T4) atau Jupyter/VS Code.
3. Sesuaikan variabel `DATA_DIR` pada sel konfigurasi awal, lalu jalankan seluruh sel secara berurutan dari atas ke bawah.

---

## 📎 Luaran & Dokumentasi Proyek

- **Kode Sumber & Aplikasi Demo:** [GitHub — `pcd-nmax-pro-ultra-galaxy`](https://github.com/DanamiStartrail/pcd-nmax-pro-ultra-galaxy)
- **Dataset:** [Kaggle — `rizkyyk/dataset-food-classification`](https://www.kaggle.com/datasets/rizkyyk/dataset-food-classification)
- **Laporan Akhir:** [Dokumen Laporan Akhir — Kelompok NMAX (PDF)](https://drive.google.com/file/d/1s9_TP3smKdFmB3Ud9E1h4ihQZeMz-3t6/view?usp=sharing)
- **Slide Presentasi:** [Slide Presentasi — Kelompok NMAX (PPT/PDF)](https://drive.google.com/file/d/1Lcp68NxxrC1xoFuGV7cWEn2W0whDv0kW/view?usp=sharing)

> *Tugas Besar Pengolahan Citra Digital (IF25-40410) — Kelompok NMAX (Kelas RA, Teknik Informatika ITERA).*

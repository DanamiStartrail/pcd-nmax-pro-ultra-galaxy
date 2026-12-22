# 🍛 Komparasi Metode Pengolahan Citra Klasik dan Deep Learning dalam Mengenali Jenis Makanan Indonesia di Kantin

<!-- BADGES -->

[![Live Demo](https://img.shields.io/badge/Demo_Aplikasi-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://dant-latihan-aplication-engineer.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Headless-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML_Klasik-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Model B](https://img.shields.io/badge/Model_B-MobileNetV2-009688?style=flat-square)](https://keras.io/api/applications/mobilenet/)

Repositori utama Tugas Besar mata kuliah **Pengolahan Citra Digital (IF25-40410)** — Kelas RA, Program Studi Teknik Informatika, Institut Teknologi Sumatera (ITERA), Semester Ganjil 2026/2027. Proyek ini mengomparasikan pendekatan **Pengolahan Citra Klasik (Model A)** dan **Deep Learning (Model B — MobileNetV2)** dalam mengenali jenis makanan Indonesia.

---

## 👥 Anggota Kelompok NMAX (Topik 3)

| No  |     NIM     | Nama Lengkap                  | Peran                         |
| :-: | :---------: | :---------------------------- | :---------------------------- |
|  1  | `123140182` | Muhammad Ghama Al Fajri       | **Project Lead**              |
|  2  | `123140197` | Muhammad Rafiq Ridho          | **Data Engineer & Annotator** |
|  3  | `123140184` | Mohd. Musyaffa Alief Athallah | **Computer Vision Engineer**  |
|  4  | `123140192` | Abi Sholihan                  | **Evaluation & QA Analyst**   |
|  5  | `124140147` | Mandanta Guru Singa           | **Application Engineer**      |

---

## 📌 Latar Belakang & Tujuan Proyek

Pengenalan jenis makanan Indonesia secara otomatis memiliki tantangan visual yang khas akibat kemiripan warna bumbu dan kuah (seperti rendang, rawon, gado-gado, dan sate), variasi pencahayaan, serta latar belakang piring yang beragam. Proyek ini bertujuan untuk:

1. Membangun _pipeline_ **Pengolahan Citra Digital Klasik (Model A)** berbasis segmentasi K-means Lab + GrabCut + morfologi serta ekstraksi fitur warna (HSV) dan tekstur (GLCM) yang dapat dijelaskan (_interpretable_).
2. Mengevaluasi kontribusi setiap tahapan praproses, segmentasi, dan fitur melalui **Studi Ablasi (Ablasi 1–5)** serta **Uji Dampak Normalisasi**.
3. Membandingkan kinerja klasifikasi (akurasi, presisi, _recall_, F1-score _macro_) dan efisiensi waktu komputasi antara **Model A (PCD Klasik)** dan **Model B (Deep Learning — MobileNetV2)**.
4. Menyediakan aplikasi web interaktif berbasis **Streamlit** untuk demonstrasi pengujian citra dan perbandingan prediksi kedua model secara langsung.

---

## 📊 Spesifikasi Dataset

- **Sumber Dataset:** Kaggle — `rizkyyk/dataset-food-classification` (Dataset Food Classification).
- **Cakupan Kelas:** 10 kelas makanan Indonesia (**Ayam Goreng**, **Gado-Gado**, **Ikan Goreng**, **Mie Goreng**, **Nasi Goreng**, **Nasi Padang**, **Rawon**, **Rendang**, **Sate**, dan **Soto**). Tiga kelas makanan Barat (`pizza`, `burger`, dan `french fries`) dikecualikan.
- **Pembagian Data:** Total **4.990 citra** terbagi menjadi data latih (`train`: **3.993 citra**), validasi (`valid`: **500 citra**), dan uji (`test`: **497 citra**) dengan penguncian keacakan (`SEED = 42`). Hanya ekstensi `.jpg`, `.jpeg`, dan `.png` yang dimuat agar data Model A dan Model B identik. Detail struktur folder ada di [data/README.md](data/README.md).

---

## 🔬 Metodologi & Skenario Eksperimen

Seluruh eksperimen dijalankan di `notebooks/Tubes_PCD_NMAX_uji_normalisasi.ipynb` dengan skenario berikut:

1. **Baseline (Histogram HSV Citra Utuh + k-NN):**
    - Citra diubah ukurannya ke $224 \times 224$ piksel tanpa _Gaussian blur_, tanpa segmentasi, dan tanpa fitur tekstur GLCM.
    - Ekstraksi histogram warna HSV 3D global (512 bin ter-normalisasi, dihitung dengan transformasi akar $\sqrt{H_{\text{HSV}}}$) lalu diklasifikasikan dengan **k-NN** (jarak Euclidean; nilai $k \in \{1, 3, 5, 7, 9\}$ dipilih dari data validasi).
2. **Model A (Pengolahan Citra Klasik — 4 Tahap):**
    - **Tahap 1 (Praproses):** _Resize_ ke ukuran $224 \times 224$ piksel (`INTER_AREA`) dan penghalusan derau dengan _Gaussian Blur_ ($5 \times 5$, $\sigma = 0$).
    - **Tahap 2 (Segmentasi Area Makanan — `kmeans_grabcut`):**
        - _K-means di ruang warna Lab_ ($K = 3$, bobot kanal $L^* = 0{,}5$): klaster latar dipilih dari klaster terbanyak pada bingkai tepi 8%.
        - _GrabCut_ (3 iterasi): diinisialisasi dari hasil K-means dengan prior inti persegi tengah 50% sebagai kemungkinan/pasti objek dan bingkai tepi 8% sebagai latar pasti.
        - _Pembersihan morfologi_: operasi _Opening_ lalu _Closing_ (elemen penstruktur elips $7 \times 7$), mempertahankan komponen terhubung dengan luas $\ge 20\%$ dari komponen terbesar, lalu mengisi lubang (_fill holes_). Apabila luas masker $< 5\%$ citra, sistem memakai seluruh citra (_fallback_).
        - Metode _Otsu thresholding_ pada kanal Saturasi (`S`) HSV tetap disertakan sebagai pembanding pada Ablasi 5.
    - **Tahap 3 (Ekstraksi Fitur):**
        - _Fitur Warna:_ Histogram warna HSV 3D ter-normalisasi ($8 \times 8 \times 8 = 512$ bin).
        - _Fitur Tekstur:_ Gray-Level Co-occurrence Matrix (**GLCM**) pada _bounding box_ objek makanan dengan kuantisasi 32 level (`levels = 33` di mana level `0` untuk piksel latar dibuang sebelum normalisasi), jarak 1 piksel, 4 arah ($0^\circ, 45^\circ, 90^\circ, 135^\circ$), simetris, mengambil rata-rata 4 properti (`contrast`, `homogeneity`, `energy`, `correlation`).
    - **Tahap 4 (Klasifikasi):**
        - **Skenario 1 (Prototipe + Jarak Gabungan):** `PrototypeClassifier` dengan jarak $d = w \cdot d_{\text{Bhattacharyya}}(H) + (1 - w) \cdot d_{\text{Euclidean}}(\text{GLCM } z\text{-score})$; bobot $w \in \{0{,}3,\ 0{,}5,\ 0{,}7\}$ dipilih dari data validasi.
        - **Skenario 2 (SVM):** _Support Vector Machine_ kernel RBF ($C \in \{1, 10, 100\}$, $\gamma \in \{\text{'scale'}, 10^{-3}, 10^{-2}\}$ dipilih dari data validasi) pada fitur gabungan $[\sqrt{H_{\text{HSV}}},\ \text{GLCM}]$ (516 dimensi) yang distandarisasi dengan `StandardScaler`.
3. **Studi Ablasi (Ablasi 1–5):**
    - Dilakukan pada kedua skenario Model A untuk mengukur pengaruh tiap komponen: (1) tanpa _Gaussian blur_, (2) tanpa segmentasi, (3) tanpa fitur warna HSV, (4) tanpa fitur tekstur GLCM, dan (5) mengganti segmentasi usulan dengan **Otsu** (pembanding).
4. **Evaluasi Segmentasi (Opsional):**
    - Mengukur kualitas masker segmentasi terhadap _ground truth_ anotasi manual (`MASK_DIR`) menggunakan metrik **Intersection over Union (IoU)** dan **Dice Coefficient** (dilewati jika `MASK_DIR = None`).
5. **Model B (Deep Learning — MobileNetV2):**
    - _Transfer learning_ **MobileNetV2** (_pretrained_ ImageNet) pada citra RGB $224 \times 224$ piksel tanpa segmentasi maupun fitur buatan tangan, dengan augmentasi data latih (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`) dan lapisan `preprocess_input` tertanam (`[-1, 1]`).
    - Dilatih dua tahap: pelatihan lapisan klasifikasi (`GlobalAveragePooling2D` + `Dropout(0.3)` + `Dense(10, softmax)`) dengan Adam ($10^{-3}$, maks. 8 _epoch_), dilanjutkan _fine-tuning_ 30 _layer_ teratas dengan Adam ($10^{-5}$, maks. 12 _epoch_), memakai `EarlyStopping` dan `ReduceLROnPlateau`.
6. **Uji Normalisasi (Dengan vs Tanpa):**
    - Membandingkan 3 kondisi pada data uji dan grid hiperparameter yang sama: (a) **asli (dengan normalisasi)**, (b) **tanpa _z-score_ & akar** (histogram tetap berupa proporsi agar jarak Bhattacharyya terdefinisi), dan (c) **tanpa normalisasi sama sekali** (histogram hitungan piksel mentah serta Model B dilatih ulang tanpa `preprocess_input` pada piksel `0–255`; Skenario 1 dilewati pada versi ini).

---

## 📈 Artefak Evaluasi & Target Kinerja

Evaluasi dijalankan pada data uji yang sama (497 citra) menggunakan **Accuracy**, **Precision (macro)**, **Recall (macro)**, **F1-Score (macro)**, metrik per kelas, _confusion matrix_, serta waktu proses per citra (diukur pada 30 sampel data uji). Target evaluasi proyek adalah **Akurasi $\ge 80\%$**, **F1 macro $\ge 0{,}80$**, dan **waktu proses $\le 3$ detik/citra**.

Seluruh hasil kuantitatif terbaru diekspor langsung oleh notebook dan ditampilkan otomatis di tab **Evaluasi & Ablasi** pada aplikasi Streamlit melalui berkas berikut:

| Berkas Artefak                 | Isi Ringkasan                                                                                                   |
| :----------------------------- | :-------------------------------------------------------------------------------------------------------------- |
| `hasil_perbandingan.csv`       | Tabel perbandingan akhir Baseline, Model A (S1 & S2), Ablasi 1–5, dan Model B beserta selisih terhadap baseline |
| `metrik_per_kelas.csv`         | Precision, recall, F1-score, dan _support_ per kelas untuk Model A (S1 & S2) dan Model B                        |
| `perbandingan_normalisasi.csv` | Skor lengkap ketiga skenario uji normalisasi fitur dan citra                                                    |
| `selisih_normalisasi.csv`      | Selisih akurasi dan F1-score terhadap versi asli (dengan normalisasi)                                           |
| `assets/confusion_matrix.png`  | Visualisasi _confusion matrix_ Model A (S1, S2 SVM) dan Model B (MobileNetV2)                                   |

---

## 📁 Struktur Repositori

```text
pcd-nmax-pro-ultra-galaxy/
├── .gitignore                        # Aturan pengabaian cache, venv, dan dataset mentah
├── README.md                         # Dokumentasi utama proyek Kelompok NMAX
├── requirements.txt                  # Daftar pustaka Python untuk aplikasi Streamlit
├── app.py                            # Antarmuka utama aplikasi produksi Streamlit (4 tab)
├── hasil_perbandingan.csv            # Output evaluasi utama & studi ablasi dari notebook
├── metrik_per_kelas.csv              # Output metrik per kelas dari notebook
├── perbandingan_normalisasi.csv      # Output lengkap uji normalisasi dari notebook
├── selisih_normalisasi.csv           # Output selisih dampak normalisasi dari notebook
├── assets/                           # Dokumentasi visual & grafik hasil evaluasi
│   └── confusion_matrix.png          # Grafik confusion matrix perbandingan akhir
├── data/
│   ├── README.md                     # Panduan sumber, pembagian, & struktur folder dataset
│   └── samples/                      # Sampel citra uji ringan untuk demo cepat Streamlit
├── models/
│   ├── README.md                     # Dokumentasi artefak bobot model terlatih
│   ├── model_a.joblib                # Bundel Model A (Prototipe, Scaler, SVM, Kelas)
│   └── model_b_mobilenetv2.keras     # Arsitektur & bobot Model B (MobileNetV2)
├── notebooks/
│   └── Tubes_PCD_NMAX_uji_normalisasi.ipynb  # Notebook eksperimen lengkap tim
└── src/
    ├── __init__.py
    ├── preprocessing.py              # Resize 224x224 & Gaussian Blur 5x5
    ├── segmentation.py               # Segmentasi K-means Lab + GrabCut & Otsu (pembanding)
    ├── feature_extraction.py         # Histogram HSV 3D (512 bin) & 4 fitur GLCM
    ├── classical_models.py           # Pemuatan & inferensi Model A (Skenario 1 & 2)
    ├── dl_pipeline.py                # Pemuatan & inferensi Model B (MobileNetV2)
    └── evaluation.py                 # Perhitungan metrik klasifikasi & IoU/Dice
```

---

## 🚀 Cara Menjalankan Proyek

### A. Menjalankan Aplikasi Demo (Streamlit) Secara Lokal

1. **Kloning repositori:**

    ```bash
    git clone [https://github.com/DanamiStartrail/pcd-nmax-pro-ultra-galaxy.git](https://github.com/DanamiStartrail/pcd-nmax-pro-ultra-galaxy.git)
    cd pcd-nmax-pro-ultra-galaxy
    ```

2. **Buat dan aktifkan _virtual environment_:**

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
    Buka alamat `http://localhost:8501` pada peramban. Aplikasi menyediakan opsi unggah citra atau pilih sampel uji, _toggle_ **Gaussian Blur (5×5)** dan metode segmentasi (**K-means Lab + GrabCut** vs **Otsu**), serta 4 tab utama: **Model A (PCD Klasik)**, **Model B (MobileNetV2)**, **Perbandingan A vs B**, dan **Evaluasi & Ablasi**.

> **Catatan Live Demo:** Aplikasi juga dapat diakses secara daring melalui tautan berikut:  
> 👉 **[Buka Aplikasi Streamlit Kelompok NMAX](https://dant-latihan-aplication-engineer.streamlit.app/)** _(perbarui tautan ini jika URL deployment final berbeda)_.

---

### B. Mereproduksi Eksperimen di Jupyter Notebook

1. Unduh dataset dari Kaggle (`rizkyyk/dataset-food-classification`) dan susun struktur direktorinya sesuai panduan pada [data/README.md](data/README.md).
2. Buka berkas `notebooks/Tubes_PCD_NMAX_uji_normalisasi.ipynb` melalui Google Colab (disarankan menggunakan _runtime_ GPU T4; notebook menggunakan `kagglehub` untuk mengunduh dataset otomatis).
3. Sesuaikan variabel `DATA_DIR` dan `SPLIT_DIRS` bila perlu, lalu jalankan seluruh sel secara berurutan dari atas ke bawah. Di sel terakhir, notebook akan mengekspor dan mengunduh `model_a.joblib`, `model_b_mobilenetv2.keras`, `hasil_perbandingan.csv`, `confusion_matrix.png`, `metrik_per_kelas.csv`, `perbandingan_normalisasi.csv`, dan `selisih_normalisasi.csv`.

---

## 📎 Luaran & Dokumentasi Proyek

- **Kode Sumber & Aplikasi Demo:** [GitHub — `pcd-nmax-pro-ultra-galaxy`](https://github.com/DanamiStartrail/pcd-nmax-pro-ultra-galaxy)
- **Dataset:** [Kaggle — `rizkyyk/dataset-food-classification`](https://www.kaggle.com/datasets/rizkyyk/dataset-food-classification)
- **Laporan Akhir:** [Dokumen Laporan Akhir — Kelompok NMAX (PDF)](https://drive.google.com/file/d/1s9_TP3smKdFmB3Ud9E1h4ihQZeMz-3t6/view?usp=sharing)
- **Slide Presentasi:** [Slide Presentasi — Kelompok NMAX (PPT/PDF)](https://drive.google.com/file/d/1Lcp68NxxrC1xoFuGV7cWEn2W0whDv0kW/view?usp=sharing)

> _Tugas Besar Pengolahan Citra Digital (IF25-40410) — Kelompok NMAX (Kelas RA, Teknik Informatika ITERA)._

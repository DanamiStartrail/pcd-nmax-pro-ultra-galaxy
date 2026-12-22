# 📂 Dokumentasi Dataset (`data/`)

## Sumber Dataset

- **Nama Dataset:** Dataset Food Classification (Indonesian Food)
- **Sumber:** Kaggle — [`rizkyyk/dataset-food-classification`](https://www.kaggle.com/datasets/rizkyyk/dataset-food-classification)
- **Cakupan Kelas:** **10 kelas makanan Indonesia**, yaitu:
  `Ayam Goreng`, `Gado-Gado`, `Ikan Goreng`, `Mie Goreng`, `Nasi Goreng`, `Nasi Padang`, `Rawon`, `Rendang`, `Sate`, dan `Soto`.
- **Kelas yang Dikecualikan:** 3 kelas makanan Barat (`pizza`, `burger`, `french fries` termasuk variasi nama `french_fries` / `frenchfries`) otomatis dilewati oleh variabel `EXCLUDE` di notebook.
- **Format Citra:** Hanya berkas berekstensi `.jpg`, `.jpeg`, dan `.png` yang dimuat agar daftar data latih/validasi/uji antara Model A dan Model B identik (format lain seperti `.gif`/`.bmp` dilewati).

## Pembagian Data

Total **4.990 citra** mengikuti pembagian bawaan dataset (dikunci dengan `SEED = 42`):

| Split            | Nama Folder (`SPLIT_DIRS`) | Jumlah Citra |
| :--------------- | :------------------------- | :----------: |
| Latih (`train`)  | `train/`                   |    3.993     |
| Validasi (`val`) | `valid/`                   |     500      |
| Uji (`test`)     | `test/`                    |     497      |
| **Total**        | —                          |  **4.990**   |

## Struktur Direktori untuk Reproduksi Notebook

Dataset mentah berukuran besar tidak diunggah ke repositori GitHub (diabaikan melalui `.gitignore`). Saat dijalankan di Google Colab, notebook mengunduh dataset via `kagglehub` dan mengarah ke `/kaggle/input/dataset-food-classification/dataset_gambar`. Jika dijalankan secara lokal, susun direktori dengan struktur berikut dan arahkan variabel `DATA_DIR` ke folder induknya:

```text
DATA_DIR/
├── train/
│   ├── <nama_kelas_1>/*.jpg
│   └── ...
├── valid/
│   ├── <nama_kelas_1>/*.jpg
│   └── ...
└── test/
    ├── <nama_kelas_1>/*.jpg
    └── ...
```

_(Opsional: untuk menjalankan evaluasi segmentasi IoU/Dice pada Bagian 6 notebook, isi variabel `MASK_DIR` dengan path folder masker anotasi manual `.png` yang memiliki nama file sama dengan citra uji.)_

## Folder `data/samples/`

Berisi beberapa contoh citra makanan Indonesia berukuran ringan (`.jpg`/`.jpeg`/`.png`) yang digunakan oleh aplikasi Streamlit (`app.py`) untuk fitur pengujian cepat tanpa unggah manual.

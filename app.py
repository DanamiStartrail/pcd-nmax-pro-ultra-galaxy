import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image

from src.classical_models import load_model_a, predict_model_a
from src.dl_pipeline import load_model_b, predict_model_b
from src.feature_extraction import extract_all
from src.preprocessing import bgr_to_rgb, pil_to_bgr, preprocess
from src.segmentation import segment

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
SAMPLES_DIR = ROOT_DIR / "data" / "samples"
ASSETS_DIR = ROOT_DIR / "assets"

MODEL_A_PATH = MODELS_DIR / "model_a.joblib"
MODEL_B_PATH = MODELS_DIR / "model_b_mobilenetv2.keras"
EVAL_CSV_PATH = ROOT_DIR / "hasil_perbandingan.csv"
PER_CLASS_CSV_PATH = ROOT_DIR / "metrik_per_kelas.csv"
NORM_CMP_CSV_PATH = ROOT_DIR / "perbandingan_normalisasi.csv"
NORM_DIFF_CSV_PATH = ROOT_DIR / "selisih_normalisasi.csv"
CM_ASSET_PATH = ASSETS_DIR / "confusion_matrix.png"
CM_ROOT_PATH = ROOT_DIR / "confusion_matrix.png"

DEFAULT_CLASSES = [
    "ayam_goreng",
    "bakso",
    "gado_gado",
    "gudeg",
    "nasi_goreng",
    "opor_ayam",
    "pempek",
    "rawon",
    "rendang",
    "soto",
]

st.set_page_config(
    page_title="Klasifikasi Makanan Indonesia - Kelompok NMAX",
    page_icon="🍛",
    layout="wide",
)


@st.cache_resource
def get_cached_model_a():
    return load_model_a(MODEL_A_PATH)


@st.cache_resource
def get_cached_model_b():
    return load_model_b(MODEL_B_PATH)


def format_label(label: str) -> str:
    return label.replace("_", " ").title()


def plot_hsv_histogram(hist):
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot(hist, color="#FF6F00", linewidth=1.0)
    ax.fill_between(range(len(hist)), hist, color="#FF6F00", alpha=0.25)
    ax.set_title("Histogram Warna HSV 3D (512 Bin Ter-normalisasi)", fontsize=10)
    ax.set_xlabel("Indeks Bin HSV")
    ax.set_ylabel("Proporsi Piksel")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


st.title("🍛 Pengenalan Jenis Makanan Indonesia di Kantin")
st.caption(
    "Tugas Besar Pengolahan Citra Digital (IF25-40410) — Kelompok NMAX | "
    "Model A (K-means Lab + GrabCut + HSV + GLCM + SVM/Prototipe) vs Model B (MobileNetV2)"
)

bundle_a = get_cached_model_a()
model_b = get_cached_model_b()
class_names = (
    [str(c) for c in bundle_a["classes"]]
    if bundle_a is not None and "classes" in bundle_a
    else DEFAULT_CLASSES
)

# Sidebar status model, input citra, dan konfigurasi Model A
with st.sidebar:
    st.header("Status Model")
    if bundle_a is not None:
        st.success("Model A (`model_a.joblib`) siap")
    else:
        st.warning("`models/model_a.joblib` belum ditemukan")

    if model_b is not None:
        st.success("Model B (`model_b_mobilenetv2.keras`) siap")
    else:
        st.warning("`models/model_b_mobilenetv2.keras` belum ditemukan")

    st.divider()
    st.header("Input Citra Makanan")
    sample_files = sorted(
        [
            p
            for p in SAMPLES_DIR.glob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
    )

    input_mode = st.radio(
        "Pilih sumber gambar:",
        ["Unggah Gambar Sendiri", "Gunakan Sampel Uji"],
        index=0,
    )

    selected_image: Image.Image | None = None
    if input_mode == "Unggah Gambar Sendiri":
        uploaded = st.file_uploader(
            "Unggah foto makanan (JPG/PNG)", type=["jpg", "jpeg", "png"]
        )
        if uploaded is not None:
            selected_image = Image.open(uploaded)
    else:
        if sample_files:
            chosen_sample = st.selectbox(
                "Pilih foto sampel:",
                sample_files,
                format_func=lambda p: p.name,
            )
            selected_image = Image.open(chosen_sample)
        else:
            st.info("Belum ada file gambar di folder `data/samples/`.")

    st.divider()
    st.header("Konfigurasi Model A")
    use_blur = st.checkbox("Aktifkan Gaussian Blur (5×5)", value=True)
    seg_method = st.radio(
        "Metode segmentasi:",
        ["kmeans_grabcut", "otsu"],
        index=0,
        format_func=lambda m: (
            "K-means Lab + GrabCut (Usulan)"
            if m == "kmeans_grabcut"
            else "Otsu Saturasi HSV (Pembanding)"
        ),
    )

tab_a, tab_b, tab_cmp, tab_eval = st.tabs(
    [
        "🔬 Model A (PCD Klasik)",
        "🧠 Model B (MobileNetV2)",
        "⚖️ Perbandingan A vs B",
        "📊 Evaluasi & Ablasi",
    ]
)

if selected_image is None:
    for tab in (tab_a, tab_b, tab_cmp):
        with tab:
            st.info(
                "Silakan unggah foto makanan Indonesia atau pilih sampel uji melalui panel di sebelah kiri."
            )
else:
    img_bgr = pil_to_bgr(selected_image)

    # Jalankan Pipeline Model A
    t0_a = time.perf_counter()
    preprocessed_bgr = preprocess(img_bgr, use_blur=use_blur)
    seg_res = segment(preprocessed_bgr, method=seg_method)
    hist_vec, glcm_vec, glcm_dict = extract_all(preprocessed_bgr, seg_res["mask"])
    pred_a = (
        predict_model_a(bundle_a, hist_vec, glcm_vec) if bundle_a is not None else None
    )
    time_a_ms = (time.perf_counter() - t0_a) * 1000.0

    # Jalankan Pipeline Model B
    pred_b = None
    time_b_ms = 0.0
    if model_b is not None:
        t0_b = time.perf_counter()
        pred_b = predict_model_b(model_b, img_bgr, class_names)
        time_b_ms = (time.perf_counter() - t0_b) * 1000.0

    # TAB 1: MODEL A
    with tab_a:
        st.subheader("Tahapan Pengolahan Citra Klasik (Model A)")
        if seg_method == "kmeans_grabcut":
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.image(
                bgr_to_rgb(preprocessed_bgr),
                caption="1. Resize 224×224" + (" + Blur" if use_blur else ""),
                use_container_width=True,
            )
            c2.image(
                seg_res["init_mask"],
                caption="2. K-means Lab (Awal)",
                use_container_width=True,
            )
            c3.image(
                seg_res["grabcut_mask"],
                caption="3. GrabCut",
                use_container_width=True,
            )
            c4.image(
                seg_res["mask"],
                caption="4. Morfologi & Isi Lubang",
                use_container_width=True,
            )
            c5.image(
                bgr_to_rgb(seg_res["segmented"]),
                caption="5. Hasil Segmentasi",
                use_container_width=True,
            )
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.image(
                bgr_to_rgb(preprocessed_bgr),
                caption="1. Resize 224×224" + (" + Blur" if use_blur else ""),
                use_container_width=True,
            )
            c2.image(
                seg_res["s_channel"],
                caption="2. Kanal Saturasi (S) HSV",
                use_container_width=True,
            )
            c3.image(
                seg_res["mask"],
                caption="3. Masker Otsu + Morfologi",
                use_container_width=True,
            )
            c4.image(
                bgr_to_rgb(seg_res["segmented"]),
                caption="4. Hasil Segmentasi",
                use_container_width=True,
            )

        if seg_res["fallback_triggered"]:
            st.info(
                "Luas area hasil segmentasi < 5% citra, sehingga masker otomatis "
                "dikembalikan ke seluruh citra (fallback)."
            )

        if seg_method != "kmeans_grabcut" or not use_blur:
            st.caption(
                "Catatan: bobot `model_a.joblib` dilatih dengan `use_blur=True` dan "
                "segmentasi `kmeans_grabcut`. Perubahan opsi di sidebar berguna untuk "
                "eksplorasi visual dan perbandingan ablasi."
            )

        col_feat1, col_feat2 = st.columns([1.2, 1])
        with col_feat1:
            fig_hist = plot_hsv_histogram(hist_vec)
            st.pyplot(fig_hist)
            plt.close(fig_hist)
        with col_feat2:
            st.markdown("**Fitur Tekstur GLCM (Area Makanan)**")
            df_glcm = pd.DataFrame(
                {
                    "Properti GLCM": [k.title() for k in glcm_dict.keys()],
                    "Nilai": [round(v, 5) for v in glcm_dict.values()],
                }
            )
            st.dataframe(df_glcm, hide_index=True, use_container_width=True)

        st.divider()
        if pred_a is not None:
            col_s2, col_s1 = st.columns(2)
            with col_s2:
                st.success(
                    f"**Skenario 2 — SVM RBF:** {format_label(pred_a['label'])} "
                    f"({time_a_ms:.1f} ms)"
                )
                if pred_a["top3"]:
                    df_top3_a = pd.DataFrame(
                        {
                            "Peringkat": list(range(1, len(pred_a["top3"]) + 1)),
                            "Jenis Makanan": [
                                format_label(lbl) for lbl, _ in pred_a["top3"]
                            ],
                            f"{pred_a['score_type']} (%)": [
                                round(p * 100, 2) for _, p in pred_a["top3"]
                            ],
                        }
                    )
                    st.dataframe(df_top3_a, hide_index=True, use_container_width=True)
            with col_s1:
                if pred_a["proto_label"] is not None:
                    w_txt = (
                        f", w={pred_a['proto_w']:.1f}"
                        if pred_a["proto_w"] is not None
                        else ""
                    )
                    st.info(
                        f"**Skenario 1 — Prototipe ({w_txt.lstrip(', ')}):** "
                        f"{format_label(pred_a['proto_label'])} "
                        f"(jarak min: {pred_a['proto_distance']:.4f})"
                    )
                    if pred_a["proto_top3"]:
                        df_proto = pd.DataFrame(
                            {
                                "Peringkat": list(
                                    range(1, len(pred_a["proto_top3"]) + 1)
                                ),
                                "Jenis Makanan": [
                                    format_label(lbl) for lbl, _ in pred_a["proto_top3"]
                                ],
                                "Jarak Gabungan": [
                                    round(d, 4) for _, d in pred_a["proto_top3"]
                                ],
                            }
                        )
                        st.dataframe(
                            df_proto, hide_index=True, use_container_width=True
                        )
        else:
            st.warning(
                "Letakkan `model_a.joblib` di folder `models/` untuk menampilkan prediksi kelas Model A."
            )

    # TAB 2: MODEL B
    with tab_b:
        st.subheader("Inferensi Deep Learning (Model B — MobileNetV2)")
        col_img, col_res = st.columns([1, 1.3])
        with col_img:
            st.image(
                selected_image,
                caption="Citra Masukan (224×224 RGB)",
                use_container_width=True,
            )
            st.caption(
                "Normalisasi `preprocess_input` MobileNetV2 sudah tertanam di dalam berkas `.keras`."
            )
        with col_res:
            if pred_b is not None:
                st.success(
                    f"**Prediksi Model B (MobileNetV2):** {format_label(pred_b['label'])}"
                )
                st.metric(
                    "Tingkat Keyakinan (Confidence)",
                    f"{pred_b['confidence'] * 100:.2f}%",
                    f"Waktu proses: {time_b_ms:.1f} ms",
                )
                st.markdown("**Top-3 Probabilitas Kelas:**")
                df_top3 = pd.DataFrame(
                    {
                        "Peringkat": list(range(1, len(pred_b["top3"]) + 1)),
                        "Jenis Makanan": [
                            format_label(lbl) for lbl, _ in pred_b["top3"]
                        ],
                        "Probabilitas (%)": [
                            round(p * 100, 2) for _, p in pred_b["top3"]
                        ],
                    }
                )
                st.dataframe(df_top3, hide_index=True, use_container_width=True)
            else:
                st.warning(
                    "Letakkan `model_b_mobilenetv2.keras` di folder `models/` untuk menjalankan inferensi Model B."
                )

    # TAB 3: PERBANDINGAN
    with tab_cmp:
        st.subheader("Perbandingan Hasil Prediksi & Kecepatan Komputasi")
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("### 🔬 Model A (PCD Klasik)")
            if pred_a is not None:
                st.metric("Prediksi Utama (SVM)", format_label(pred_a["label"]))
                st.metric("Waktu Inferensi", f"{time_a_ms:.1f} ms")
                if pred_a["confidence"] is not None:
                    st.write(
                        f"{pred_a['score_type']}: **{pred_a['confidence'] * 100:.2f}%**"
                    )
                if pred_a["proto_label"] is not None:
                    st.caption(
                        f"Skenario 1 (Prototipe): **{format_label(pred_a['proto_label'])}**"
                    )
            else:
                st.info("`model_a.joblib` belum dimuat.")

        with col_right:
            st.markdown("### 🧠 Model B (MobileNetV2)")
            if pred_b is not None:
                st.metric("Prediksi Utama", format_label(pred_b["label"]))
                st.metric("Waktu Inferensi", f"{time_b_ms:.1f} ms")
                st.write(f"Probabilitas: **{pred_b['confidence'] * 100:.2f}%**")
            else:
                st.info("`model_b_mobilenetv2.keras` belum dimuat.")

        if pred_a is not None and pred_b is not None:
            st.divider()
            if pred_a["label"] == pred_b["label"]:
                st.success(
                    f"Kedua model sepakat memprediksi **{format_label(pred_a['label'])}**."
                )
            else:
                st.warning(
                    f"Prediksi berbeda — Model A: **{format_label(pred_a['label'])}**, "
                    f"Model B: **{format_label(pred_b['label'])}**."
                )

# TAB 4: EVALUASI & ABLASI
with tab_eval:
    st.subheader("1. Ringkasan Hasil Evaluasi & Studi Ablasi")
    if EVAL_CSV_PATH.exists():
        df_eval = pd.read_csv(EVAL_CSV_PATH)
        st.dataframe(df_eval, hide_index=True, use_container_width=True)
    else:
        st.info(
            "Letakkan file `hasil_perbandingan.csv` dari notebook tim di folder root repositori "
            "untuk menampilkan tabel perbandingan utama secara otomatis."
        )

    cm_path = CM_ASSET_PATH if CM_ASSET_PATH.exists() else CM_ROOT_PATH
    if cm_path.exists():
        st.image(
            str(cm_path),
            caption="Confusion Matrix Model A (S1, S2 SVM) dan Model B (MobileNetV2)",
            use_container_width=True,
        )

    st.divider()
    st.subheader("2. Metrik Per Kelas (Data Uji)")
    if PER_CLASS_CSV_PATH.exists():
        df_kelas = pd.read_csv(PER_CLASS_CSV_PATH)
        if {"Kelas", "Model", "f1"}.issubset(df_kelas.columns):
            st.markdown("**Ringkasan F1-Score per Kelas:**")
            pivot_f1 = df_kelas.pivot(
                index="Kelas", columns="Model", values="f1"
            ).round(3)
            st.dataframe(pivot_f1, use_container_width=True)
        with st.expander(
            "Lihat tabel lengkap Precision, Recall, F1, & Support per kelas"
        ):
            st.dataframe(df_kelas, hide_index=True, use_container_width=True)
    else:
        st.info(
            "Letakkan file `metrik_per_kelas.csv` di folder root repositori untuk "
            "menampilkan F1-score dan rincian metrik tiap kelas."
        )

    st.divider()
    st.subheader("3. Uji Dampak Normalisasi Fitur & Citra")
    if NORM_CMP_CSV_PATH.exists():
        st.markdown("**Skor Lengkap Tiap Versi Normalisasi:**")
        df_norm_cmp = pd.read_csv(NORM_CMP_CSV_PATH)
        st.dataframe(df_norm_cmp, hide_index=True, use_container_width=True)
    else:
        st.info(
            "Letakkan file `perbandingan_normalisasi.csv` di folder root repositori "
            "untuk menampilkan perbandingan skor lengkap dengan vs tanpa normalisasi."
        )

    if NORM_DIFF_CSV_PATH.exists():
        st.markdown("**Selisih Terhadap Versi Asli (Dengan Normalisasi):**")
        df_norm_diff = pd.read_csv(NORM_DIFF_CSV_PATH)
        st.dataframe(df_norm_diff, hide_index=True, use_container_width=True)
    else:
        st.info(
            "Letakkan file `selisih_normalisasi.csv` di folder root repositori "
            "untuk menampilkan tabel selisih dampak normalisasi."
        )

    st.caption(
        "Catatan: jumlah data uji sekitar 500 citra (497 citra), sehingga selisih F1 di bawah "
        "0,02 (~2–3 poin persentase) masih dapat berasal dari variasi acak."
    )

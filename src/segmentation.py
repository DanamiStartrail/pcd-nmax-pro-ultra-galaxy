import cv2
import numpy as np

SEED = 42
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

# Parameter segmentasi (identik dengan Tubes_PCD_NMAX_uji_normalisasi.ipynb)
SEG_METHOD = "kmeans_grabcut"  # 'kmeans_grabcut' (usulan) atau 'otsu' (pembanding)
SEG_K = 3  # jumlah klaster K-means
SEG_L_WEIGHT = 0.5  # bobot kanal L* (a*, b* berbobot 1)
SEG_BORDER = 0.08  # lebar bingkai tepi (proporsi sisi) untuk klaster latar
SEG_CENTER = 0.50  # sisi persegi tengah (proporsi) = prior objek makanan
SEG_GC_ITER = 3  # jumlah iterasi GrabCut
SEG_MIN_FRAC = 0.05  # mask < 5% citra -> fallback pakai seluruh citra
SEG_KEEP_RATIO = 0.20  # komponen dipertahankan jika luas >= 20% komponen terbesar


def _seg_otsu(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pembanding: Otsu pada kanal saturasi HSV + morfologi (opening lalu closing)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s_channel = hsv[..., 1]
    _, mask_otsu = cv2.threshold(s_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(mask_otsu, cv2.MORPH_OPEN, KERNEL)
    mask_final = cv2.morphologyEx(m, cv2.MORPH_CLOSE, KERNEL)
    return s_channel, mask_otsu, mask_final


def _kmeans_lab_init(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Tahap 1: K-means di ruang Lab. Klaster latar = paling banyak menempati bingkai tepi."""
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= SEG_L_WEIGHT
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(SEED)
    _, lbl, _ = cv2.kmeans(
        lab.reshape(-1, 3), SEG_K, None, crit, 3, cv2.KMEANS_PP_CENTERS
    )
    lbl = lbl.reshape(h, w)

    b = max(1, int(SEG_BORDER * min(h, w)))
    ring = np.ones((h, w), dtype=bool)
    ring[b:-b, b:-b] = False
    bg_id = int(np.bincount(lbl[ring], minlength=SEG_K).argmax())
    return (lbl != bg_id).astype(np.uint8), lbl, bg_id


def _grabcut_refine(
    img_bgr: np.ndarray, fg0: np.ndarray, lbl: np.ndarray, bg_id: int
) -> np.ndarray:
    """Tahap 2: GrabCut dari inisialisasi K-means + prior persegi tengah + bingkai tepi."""
    h, w = fg0.shape
    gc = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc[fg0 == 1] = cv2.GC_PR_FGD

    b = max(1, int(SEG_BORDER * min(h, w)))
    gc[:b, :] = gc[-b:, :] = gc[:, :b] = gc[:, -b:] = cv2.GC_BGD

    my, mx = int(h * (1 - SEG_CENTER) / 2), int(w * (1 - SEG_CENTER) / 2)
    core = np.zeros((h, w), dtype=bool)
    core[my : h - my, mx : w - mx] = True
    gc[core & (fg0 == 1)] = cv2.GC_FGD

    if not ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).any():
        return fg0

    bgd = np.zeros((1, 65), dtype=np.float64)
    fgd = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(img_bgr, gc, None, bgd, fgd, SEG_GC_ITER, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return fg0
    return ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)


def _clean_mask(m01: np.ndarray) -> np.ndarray:
    """Morfologi (opening, closing) + simpan komponen terhubung besar + isi lubang."""
    m = m01.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, KERNEL)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, KERNEL)

    n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m

    areas = st[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, a in enumerate(areas) if a >= SEG_KEEP_RATIO * areas.max()]
    m = np.isin(cc, keep).astype(np.uint8) * 255

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 255, cv2.FILLED)
    return out


def segment(
    img_bgr: np.ndarray, use_seg: bool = True, method: str | None = None
) -> dict:
    """Segmentasi area makanan. Mengembalikan masker final beserta tahapan visual untuk UI."""
    chosen = method or SEG_METHOD
    full = np.full(img_bgr.shape[:2], 255, dtype=np.uint8)
    fallback = False

    if not use_seg:
        return {
            "method": "none",
            "s_channel": None,
            "init_mask": full,
            "grabcut_mask": None,
            "mask": full,
            "segmented": img_bgr.copy(),
            "fallback_triggered": False,
        }

    if chosen == "otsu":
        s_channel, mask_otsu, mask = _seg_otsu(img_bgr)
        if mask.mean() / 255.0 < SEG_MIN_FRAC:
            mask = full
            fallback = True
        return {
            "method": "otsu",
            "s_channel": s_channel,
            "init_mask": mask_otsu,
            "grabcut_mask": None,
            "mask": mask,
            "segmented": cv2.bitwise_and(img_bgr, img_bgr, mask=mask),
            "fallback_triggered": fallback,
        }

    # Metode usulan: K-means Lab -> GrabCut -> pembersihan morfologi
    fg0, lbl, bg_id = _kmeans_lab_init(img_bgr)
    init_mask = fg0 * 255
    if fg0.mean() < SEG_MIN_FRAC:
        return {
            "method": "kmeans_grabcut",
            "s_channel": None,
            "init_mask": init_mask,
            "grabcut_mask": init_mask,
            "mask": full,
            "segmented": img_bgr.copy(),
            "fallback_triggered": True,
        }

    gc01 = _grabcut_refine(img_bgr, fg0, lbl, bg_id)
    grabcut_mask = gc01 * 255
    mask = _clean_mask(gc01)
    if mask.mean() / 255.0 < SEG_MIN_FRAC:
        mask = full
        fallback = True

    return {
        "method": "kmeans_grabcut",
        "s_channel": None,
        "init_mask": init_mask,
        "grabcut_mask": grabcut_mask,
        "mask": mask,
        "segmented": cv2.bitwise_and(img_bgr, img_bgr, mask=mask),
        "fallback_triggered": fallback,
    }


def segment_mask(
    img_bgr: np.ndarray, use_seg: bool = True, method: str | None = None
) -> np.ndarray:
    """Versi ringkas jika hanya membutuhkan array masker biner uint8 {0, 255}."""
    return segment(img_bgr, use_seg=use_seg, method=method)["mask"]

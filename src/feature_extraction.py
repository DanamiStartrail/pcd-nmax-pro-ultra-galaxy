import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

H_BINS = (8, 8, 8)
GLCM_LEVELS = 32
GLCM_PROPS = ["contrast", "homogeneity", "energy", "correlation"]


def color_hist(img_bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Menghitung histogram warna HSV 3D ter-normalisasi (512 dimensi)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, list(H_BINS), [0, 180, 0, 256, 0, 256])
    hist = hist.flatten().astype(np.float64)
    total = hist.sum()
    return hist / total if total > 0 else hist


def glcm_feats(
    img_bgr: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, dict[str, float]]:
    """Menghitung 4 fitur tekstur GLCM pada bounding box area objek makanan."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    if mask is not None and np.any(mask > 0):
        ys, xs = np.where(mask > 0)
        y0, y1 = ys.min(), ys.max() + 1
        x0, x1 = xs.min(), xs.max() + 1
        gray_crop = gray[y0:y1, x0:x1]
        mask_crop = mask[y0:y1, x0:x1]
    else:
        gray_crop = gray
        mask_crop = np.full_like(gray, 255)

    # Kuantisasi 1..31 untuk makanan, 0 untuk latar belakang di luar masker
    quantized = (
        np.floor(gray_crop.astype(np.float32) / 256.0 * (GLCM_LEVELS - 1)).astype(
            np.uint8
        )
        + 1
    )
    quantized[mask_crop == 0] = 0

    angles = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(
        quantized,
        distances=[1],
        angles=angles,
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=False,
    )

    # Buang level 0 (piksel latar belakang) sebelum normalisasi & hitung properti
    glcm_obj = glcm[1:, 1:, :, :].astype(np.float64)
    denom = glcm_obj.sum(axis=(0, 1), keepdims=True)
    glcm_norm = np.divide(glcm_obj, denom, out=np.zeros_like(glcm_obj), where=denom > 0)

    feat_dict: dict[str, float] = {}
    feat_list: list[float] = []
    for prop in GLCM_PROPS:
        val = float(graycoprops(glcm_norm, prop).mean())
        feat_dict[prop] = val
        feat_list.append(val)

    return np.array(feat_list, dtype=np.float64), feat_dict


def extract_all(
    img_bgr: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Mengekstrak histogram HSV dan fitur tekstur GLCM sekaligus."""
    hist = color_hist(img_bgr, mask)
    glcm_vec, glcm_dict = glcm_feats(img_bgr, mask)
    return hist, glcm_vec, glcm_dict

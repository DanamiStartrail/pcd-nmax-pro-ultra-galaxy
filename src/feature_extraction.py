import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

H_BINS = (8, 8, 8)  # Histogram HSV 3D -> 512 bin
GLCM_LEVELS = 32
GLCM_PROPS = ["contrast", "homogeneity", "energy", "correlation"]


def color_hist(
    img_bgr: np.ndarray, mask: np.ndarray | None = None, norm: bool = True
) -> np.ndarray:
    """Menghitung histogram warna HSV 3D (512 dimensi) pada area masker makanan."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = (
        cv2.calcHist([hsv], [0, 1, 2], mask, list(H_BINS), [0, 180, 0, 256, 0, 256])
        .flatten()
        .astype(np.float64)
    )
    return hist / (hist.sum() + 1e-12) if norm else hist


def glcm_feats(
    img_bgr: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, dict[str, float]]:
    """Menghitung 4 fitur tekstur GLCM pada bounding box area objek makanan."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    if mask is not None:
        ys, xs = np.where(mask > 0)
        if len(ys) == 0 or len(xs) == 0:
            zeros = np.zeros(len(GLCM_PROPS), dtype=np.float64)
            return zeros, {prop: 0.0 for prop in GLCM_PROPS}
        y0, y1 = ys.min(), ys.max() + 1
        x0, x1 = xs.min(), xs.max() + 1
        g, m = gray[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    else:
        g = gray
        m = np.full_like(gray, 255)

    # Kuantisasi level 1..GLCM_LEVELS-1 untuk area makanan; 0 untuk latar belakang
    q = (g.astype(np.float32) / 256.0 * (GLCM_LEVELS - 1)).astype(np.uint8) + 1
    q[m == 0] = 0

    P = graycomatrix(
        q,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=GLCM_LEVELS + 1,
        symmetric=True,
        normed=False,
    )
    P = P[1:, 1:, :, :].astype(np.float64)  # buang level 0 (luar area makanan)
    s = P.sum(axis=(0, 1), keepdims=True)
    s[s == 0] = 1
    P = P / s

    feat_dict = {prop: float(graycoprops(P, prop).mean()) for prop in GLCM_PROPS}
    feat_vec = np.array([feat_dict[prop] for prop in GLCM_PROPS], dtype=np.float64)
    return feat_vec, feat_dict


def extract_all(
    img_bgr: np.ndarray, mask: np.ndarray, norm_hist: bool = True
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Mengekstrak histogram HSV dan 4 fitur tekstur GLCM sekaligus."""
    hist = color_hist(img_bgr, mask, norm=norm_hist)
    glcm_vec, glcm_dict = glcm_feats(img_bgr, mask)
    return hist, glcm_vec, glcm_dict

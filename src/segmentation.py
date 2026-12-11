import cv2
import numpy as np

KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def segment(img_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """Tahap 2 Model A: Segmentasi HSV (kanal S) + Otsu + Morfologi Opening-Closing."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:, :, 1]

    _, otsu_mask = cv2.threshold(s_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    opened = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, KERNEL)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, KERNEL)

    # Fallback jika area objek terdeteksi kurang dari 5% luas citra
    if np.mean(closed > 0) < 0.05:
        final_mask = np.full_like(closed, 255)
    else:
        final_mask = closed

    segmented = cv2.bitwise_and(img_bgr, img_bgr, mask=final_mask)

    return {
        "hsv": hsv,
        "s_channel": s_channel,
        "otsu_mask": otsu_mask,
        "mask": final_mask,
        "segmented": segmented,
    }

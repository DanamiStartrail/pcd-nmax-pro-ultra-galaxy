import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def compute_iou_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[float, float]:
    """Menghitung skor Intersection over Union (IoU) dan Dice Coefficient."""
    pred_bin = pred_mask > 0
    gt_bin = gt_mask > 0

    intersection = np.logical_and(pred_bin, gt_bin).sum()
    union = np.logical_or(pred_bin, gt_bin).sum()
    denom_dice = pred_bin.sum() + gt_bin.sum()

    iou = float(intersection / union) if union > 0 else 1.0
    dice = float((2.0 * intersection) / denom_dice) if denom_dice > 0 else 1.0
    return iou, dice


def metrics(y_true: list | np.ndarray, y_pred: list | np.ndarray) -> dict[str, float]:
    """Menghitung metrik evaluasi klasifikasi utama (Accuracy dan Macro F1-Score)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }

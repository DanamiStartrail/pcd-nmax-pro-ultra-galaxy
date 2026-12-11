from pathlib import Path

import cv2
import keras
import numpy as np

DL_IMG_SIZE = 224


def load_model_b(model_path: str | Path):
    """Memuat arsitektur & bobot MobileNetV2 (.keras) tanpa mengompilasi ulang optimizer."""
    path = Path(model_path)
    if not path.exists():
        return None
    return keras.models.load_model(str(path), compile=False)


def predict_model_b(model, img_bgr: np.ndarray, classes: list[str]) -> dict:
    """Menjalankan inferensi Model B (MobileNetV2) pada satu citra BGR."""
    resized = cv2.resize(
        img_bgr, (DL_IMG_SIZE, DL_IMG_SIZE), interpolation=cv2.INTER_AREA
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)

    # Layer preprocess_input sudah tertanam di dalam model_b_mobilenetv2.keras
    batch = np.expand_dims(rgb, axis=0)
    probs = model.predict(batch, verbose=0)[0]

    order = np.argsort(probs)[::-1]
    best_idx = int(order[0])
    pred_label = classes[best_idx] if best_idx < len(classes) else f"Kelas-{best_idx}"
    confidence = float(probs[best_idx])
    top3 = [
        (
            classes[int(i)] if int(i) < len(classes) else f"Kelas-{int(i)}",
            float(probs[int(i)]),
        )
        for i in order[:3]
    ]

    return {
        "label": pred_label,
        "confidence": confidence,
        "top3": top3,
    }

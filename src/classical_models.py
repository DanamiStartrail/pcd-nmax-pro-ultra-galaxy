import sys
from pathlib import Path

import joblib
import numpy as np


class PrototypeClassifier:
    """Kelas pembungkus agar objek PrototypeClassifier di model_a.joblib dapat dimuat."""

    def __init__(self, w: float = 0.7):
        self.w = w

    def _get_prototypes(self):
        h_proto = getattr(
            self,
            "proto_h",
            getattr(self, "hist_protos", getattr(self, "h_protos", None)),
        )
        g_proto = getattr(
            self,
            "proto_g",
            getattr(self, "glcm_protos", getattr(self, "g_protos", None)),
        )
        scaler = getattr(self, "scaler", None)
        classes = getattr(self, "classes_", getattr(self, "classes", None))
        return h_proto, g_proto, scaler, classes

    def predict_distances(
        self, hist: np.ndarray, glcm_vec: np.ndarray
    ) -> dict[str, float]:
        h_proto, g_proto, scaler, classes = self._get_prototypes()
        if h_proto is None or classes is None:
            return {}

        g_scaled = (
            scaler.transform(glcm_vec.reshape(1, -1))[0]
            if scaler is not None
            else glcm_vec
        )
        w = getattr(self, "w", 0.7)
        dists: dict[str, float] = {}

        for idx, cls_name in enumerate(classes):
            ph = h_proto[idx] if not isinstance(h_proto, dict) else h_proto[cls_name]
            bc = np.sum(np.sqrt(np.maximum(hist, 0) * np.maximum(ph, 0)))
            d_bhatt = float(np.sqrt(max(0.0, 1.0 - bc)))

            if g_proto is not None:
                pg = (
                    g_proto[idx] if not isinstance(g_proto, dict) else g_proto[cls_name]
                )
                d_eucl = float(np.linalg.norm(g_scaled - pg))
                dists[str(cls_name)] = w * d_bhatt + (1.0 - w) * d_eucl
            else:
                dists[str(cls_name)] = d_bhatt

        return dists


def load_model_a(model_path: str | Path) -> dict | None:
    """Memuat bundel model_a.joblib dari folder models/."""
    path = Path(model_path)
    if not path.exists():
        return None

    # Daftarkan PrototypeClassifier ke __main__ agar joblib tidak error saat unpickle
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "PrototypeClassifier"):
        setattr(main_mod, "PrototypeClassifier", PrototypeClassifier)

    return joblib.load(path)


def feat_svm(hist: np.ndarray, glcm_vec: np.ndarray, scaler) -> np.ndarray:
    """Membentuk vektor fitur Hellinger(HSV) + StandardScaler(GLCM) untuk SVM."""
    h_hellinger = np.sqrt(np.maximum(hist, 0.0))
    n_expected = getattr(scaler, "n_features_in_", len(glcm_vec))
    if n_expected == len(glcm_vec):
        g_scaled = scaler.transform(glcm_vec.reshape(1, -1))[0]
        return np.concatenate([h_hellinger, g_scaled])
    raw = np.concatenate([h_hellinger, glcm_vec])
    return scaler.transform(raw.reshape(1, -1))[0]


def predict_model_a(bundle: dict, hist: np.ndarray, glcm_vec: np.ndarray) -> dict:
    """Melakukan prediksi kelas menggunakan Model A (SVM Skenario 2 & Prototipe Skenario 1)."""
    classes = [str(c) for c in bundle["classes"]]
    svm = bundle["svm"]
    scaler = bundle["scaler"]

    x_feat = feat_svm(hist, glcm_vec, scaler).reshape(1, -1)
    pred_raw = svm.predict(x_feat)[0]

    if isinstance(pred_raw, (int, np.integer)):
        pred_label = classes[int(pred_raw)]
    else:
        pred_label = str(pred_raw)

    top3: list[tuple[str, float]] = []
    confidence = None

    if hasattr(svm, "predict_proba"):
        try:
            probs = svm.predict_proba(x_feat)[0]
            order = np.argsort(probs)[::-1]
            confidence = float(probs[order[0]])
            top3 = [(classes[i], float(probs[i])) for i in order[:3]]
        except Exception:
            pass

    if not top3 and hasattr(svm, "decision_function"):
        scores = np.ravel(svm.decision_function(x_feat))
        if len(scores) == len(classes):
            exp_s = np.exp(scores - np.max(scores))
            probs = exp_s / exp_s.sum()
            order = np.argsort(probs)[::-1]
            confidence = float(probs[order[0]])
            top3 = [(classes[i], float(probs[i])) for i in order[:3]]

    if not top3:
        top3 = [(pred_label, 1.0)]

    # Opsional: hitung juga jarak Skenario 1 (PrototypeClassifier) jika tersedia
    proto_pred = None
    proto = bundle.get("proto")
    if proto is not None and hasattr(proto, "predict_distances"):
        dists = proto.predict_distances(hist, glcm_vec)
        if dists:
            proto_pred = min(dists.items(), key=lambda x: x[1])[0]

    return {
        "label": pred_label,
        "confidence": confidence,
        "top3": top3,
        "proto_label": proto_pred,
        "classes": classes,
    }

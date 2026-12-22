import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score


class PrototypeClassifier:
    """Skenario 1 Model A: d = w * Bhattacharyya(hist HSV) + (1 - w) * Euclidean(GLCM z-score)."""

    def __init__(self, w_grid=(0.3, 0.5, 0.7), standardize: bool = True):
        self.w_grid = w_grid
        self.w = None
        self.standardize = standardize

    def fit(self, H: np.ndarray, G: np.ndarray, y: np.ndarray):
        if self.standardize:
            self.mu, self.sd = G.mean(0), G.std(0) + 1e-9
        else:
            self.mu, self.sd = np.zeros(G.shape[1]), np.ones(G.shape[1])
        Z = (G - self.mu) / self.sd
        self.classes = np.unique(y)
        self.PH = np.stack([H[y == c].mean(0) for c in self.classes])
        self.PG = np.stack([Z[y == c].mean(0) for c in self.classes])
        return self

    def _dists(self, H: np.ndarray, G: np.ndarray):
        H_safe = np.maximum(H, 0.0)
        PH_safe = np.maximum(self.PH, 0.0)
        bc = np.sqrt(H_safe) @ np.sqrt(PH_safe).T
        db = np.sqrt(np.clip(1.0 - bc, 0.0, None))  # Bhattacharyya distance
        de = cdist((G - self.mu) / self.sd, self.PG)  # Euclidean pada GLCM z-score
        return db, de

    def combined_distances(
        self, H: np.ndarray, G: np.ndarray, w: float | None = None
    ) -> np.ndarray:
        w_val = self.w if w is None else w
        db, de = self._dists(H, G)
        return w_val * db + (1.0 - w_val) * de

    def tune_w(self, H: np.ndarray, G: np.ndarray, y: np.ndarray):
        db, de = self._dists(H, G)
        scores = {
            w: accuracy_score(y, self.classes[(w * db + (1 - w) * de).argmin(1)])
            for w in self.w_grid
        }
        self.w = max(scores, key=scores.get)
        return scores

    def predict(self, H: np.ndarray, G: np.ndarray, w: float | None = None):
        dists = self.combined_distances(H, G, w=w)
        return self.classes[dists.argmin(1)]


class _TanpaSkala:
    """Pengganti StandardScaler yang tidak mengubah nilai (untuk uji tanpa normalisasi)."""

    def fit(self, X):
        return self

    def transform(self, X):
        return X


def feat_svm(H: np.ndarray, G: np.ndarray, sqrt_h: bool = True) -> np.ndarray:
    """Gabungan akar histogram HSV (Hellinger) + 4 fitur tekstur GLCM."""
    h_part = np.sqrt(np.maximum(H, 0.0)) if sqrt_h else H
    return np.hstack([h_part, G])


def _register_notebook_classes() -> None:
    """Daftarkan kelas notebook ke __main__ agar joblib.load tidak gagal saat unpickle."""
    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        return
    if not hasattr(main_mod, "PrototypeClassifier"):
        setattr(main_mod, "PrototypeClassifier", PrototypeClassifier)
    if not hasattr(main_mod, "_TanpaSkala"):
        setattr(main_mod, "_TanpaSkala", _TanpaSkala)


def _idx_to_label(raw_cls, classes: list[str]) -> str:
    if isinstance(raw_cls, (int, np.integer)):
        idx = int(raw_cls)
        if 0 <= idx < len(classes):
            return classes[idx]
        return f"Kelas-{idx}"
    return str(raw_cls)


def load_model_a(model_path: str | Path) -> dict | None:
    """Memuat bundel model_a.joblib ('proto', 'scaler', 'svm', 'classes')."""
    path = Path(model_path)
    if not path.exists():
        return None
    _register_notebook_classes()
    return joblib.load(path)


def predict_model_a(bundle: dict, hist: np.ndarray, glcm_vec: np.ndarray) -> dict:
    """Inferensi 1 citra untuk Model A: Skenario 2 (SVM) dan Skenario 1 (Prototipe)."""
    classes = [str(c) for c in bundle["classes"]]
    svm = bundle["svm"]
    scaler = bundle["scaler"]

    H = np.asarray(hist, dtype=np.float64).reshape(1, -1)
    G = np.asarray(glcm_vec, dtype=np.float64).reshape(1, -1)

    # Skenario 2: SVM RBF
    sqrt_h = not isinstance(scaler, _TanpaSkala)
    x_raw = feat_svm(H, G, sqrt_h=sqrt_h)
    if getattr(scaler, "n_features_in_", x_raw.shape[1]) == G.shape[1]:
        g_scaled = scaler.transform(G)
        x_feat = np.hstack([np.sqrt(np.maximum(H, 0.0)), g_scaled])
    else:
        x_feat = scaler.transform(x_raw)

    pred_raw = svm.predict(x_feat)[0]
    pred_label = _idx_to_label(pred_raw, classes)

    top3: list[tuple[str, float]] = []
    confidence = None
    score_type = "Skor Relatif"

    if hasattr(svm, "predict_proba"):
        try:
            probs = svm.predict_proba(x_feat)[0]
            order = np.argsort(probs)[::-1]
            confidence = float(probs[order[0]])
            top3 = [(classes[int(i)], float(probs[int(i)])) for i in order[:3]]
            score_type = "Probabilitas"
        except Exception:
            pass

    if not top3 and hasattr(svm, "decision_function"):
        scores = np.ravel(svm.decision_function(x_feat))
        if len(scores) == len(classes):
            exp_s = np.exp(scores - np.max(scores))
            probs = exp_s / exp_s.sum()
            order = np.argsort(probs)[::-1]
            confidence = float(probs[order[0]])
            top3 = [(classes[int(i)], float(probs[int(i)])) for i in order[:3]]
            score_type = "Skor Relatif (Softmax Decision Function)"

    if not top3:
        top3 = [(pred_label, 1.0)]

    # Skenario 1: Prototipe kelas + jarak gabungan
    proto_label = None
    proto_distance = None
    proto_w = None
    proto_top3: list[tuple[str, float]] = []

    proto = bundle.get("proto")
    if (
        proto is not None
        and hasattr(proto, "combined_distances")
        and hasattr(proto, "PH")
    ):
        dists = proto.combined_distances(H, G)[0]
        order_p = np.argsort(dists)
        best_p = int(order_p[0])
        proto_label = _idx_to_label(proto.classes[best_p], classes)
        proto_distance = float(dists[best_p])
        proto_w = float(proto.w) if proto.w is not None else None
        proto_top3 = [
            (_idx_to_label(proto.classes[int(i)], classes), float(dists[int(i)]))
            for i in order_p[:3]
        ]

    return {
        "label": pred_label,
        "confidence": confidence,
        "score_type": score_type,
        "top3": top3,
        "proto_label": proto_label,
        "proto_distance": proto_distance,
        "proto_w": proto_w,
        "proto_top3": proto_top3,
        "classes": classes,
    }

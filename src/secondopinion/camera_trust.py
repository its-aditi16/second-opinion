"""Predict where camera depth is likely wrong, using only what the camera provides (Milestone 4).

Inputs are computed per patch from the photo and the RAW predicted depth (before the scale fix,
because a robot without LiDAR cannot fit one). LiDAR and terrain labels are never inputs:
they are only used to build the target and to choose patches where LiDAR is a fair judge.
"""
import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FIRM, GROUND, WATER
from .trust import _blocks

FEATURES = ["log_depth", "depth_variation", "depth_edges", "brightness", "contrast", "texture", "row"]
# Without "row": row works because the robot's camera is fixed, so it will not carry over to a
# hand-held camera (e.g. a phone). This version shows what the image content alone is worth.
FEATURES_NO_ROW = [f for f in FEATURES if f != "row"]


def camera_features(rgb: np.ndarray, depth: np.ndarray, patch: int) -> dict[str, np.ndarray]:
    """One (H, W) array per input, one value per patch. Camera only: photo and predicted depth."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    d = np.maximum(depth.astype(np.float32), 0.1)
    log_d = np.log(d)
    edges = np.hypot(cv2.Sobel(log_d, cv2.CV_32F, 1, 0), cv2.Sobel(log_d, cv2.CV_32F, 0, 1))
    texture = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    bd, bg = _blocks(d, patch), _blocks(gray, patch)
    med = np.median(bd, axis=2)
    H, W = med.shape
    return {
        "log_depth": np.log(med),                                  # how far the camera thinks it is
        "depth_variation": bd.std(axis=2) / med,                   # depth spread inside the patch
        "depth_edges": _blocks(edges, patch).mean(axis=2),         # depth jumps (object borders)
        "brightness": bg.mean(axis=2),
        "contrast": bg.std(axis=2),
        "texture": _blocks(texture, patch).mean(axis=2),           # fine detail, e.g. grass vs mud
        "row": np.repeat(((np.arange(H) + 0.5) / H)[:, None], W, axis=1),  # 0 top, 1 bottom
    }


def predict_patches(rgb: np.ndarray, depth: np.ndarray, model, inputs: list[str], patch: int) -> np.ndarray:
    """Probability, per patch, that camera depth is off by more than the limit. Camera only."""
    f = camera_features(rgb, depth, patch)
    H, W = f["row"].shape
    X = pd.DataFrame({k: f[k].ravel() for k in inputs})
    return model.predict_proba(X)[:, 1].reshape(H, W)


def fair_patches(p: pd.DataFrame, cfg: dict) -> pd.Series:
    """Patches where LiDAR is a fair judge: FIRM or GROUND, low scatter, not WATER."""
    return (p.label.isin(FIRM + GROUND) & ~p.label.isin(WATER) & (p.water <= cfg["water_fraction"])
            & (p.scatter <= cfg["scatter_limit"]) & p.difference.notna())


def _boosting() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0)


def models() -> dict:
    """The learned models, as name -> (model, inputs). The simple rule is handled separately."""
    return {
        "logistic regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), FEATURES),
        "gradient boosting": (_boosting(), FEATURES),
        "gradient boosting, no row": (_boosting(), FEATURES_NO_ROW),
    }


def leave_one_recording_out(data: pd.DataFrame) -> pd.DataFrame:
    """Train on four recordings, test on the fifth, for every recording.

    Splitting patches at random would put near-identical frames from one drive on both sides.
    `data` needs the FEATURES, `seq` and the target `wrong`.
    """
    rows = []
    for test_seq in sorted(data.seq.unique()):
        train, test = data[data.seq != test_seq], data[data.seq == test_seq]
        assert not set(train.seq) & set(test.seq)
        y = test.wrong.to_numpy()
        scores = {"simple rule (farther = wronger)": test.log_depth.to_numpy()}
        for name, (m, inputs) in models().items():
            m.fit(train[inputs], train.wrong)
            scores[name] = m.predict_proba(test[inputs])[:, 1]
        for name, s in scores.items():
            rows.append({"held_out": test_seq, "method": name, "patches": len(test),
                         "share_wrong": round(float(y.mean()), 4),
                         "auc": round(roc_auc_score(y, s), 4),
                         "average_precision": round(average_precision_score(y, s), 4)})
    return pd.DataFrame(rows)

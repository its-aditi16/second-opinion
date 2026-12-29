"""Camera depth from a single photo, with a cache on disk.

Prediction is slow without a GPU, so each depth map is saved once to
data/depth/<model>/<seq>_<frame>.npz and every other script reads that file.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .data import ROOT

DEPTH_DIR = ROOT / "data" / "depth"


def short_name(model: str) -> str:
    """Folder-safe model name, e.g. 'Depth-Anything-V2-Metric-Outdoor-Small-hf'."""
    return model.split("/")[-1]


@lru_cache(maxsize=2)
def _load_v2(model: str):
    import torch
    from transformers import pipeline
    device = 0 if torch.cuda.is_available() else -1
    return pipeline("depth-estimation", model=model, device=device)


def predict_depth(rgb: np.ndarray, model: str) -> np.ndarray:
    """Depth in metres for every pixel, float32 (H, W), same size as the photo."""
    if "Depth-Anything-V2" in model:
        from PIL import Image
        out = _load_v2(model)(Image.fromarray(rgb))["predicted_depth"]
        d = np.squeeze(out.detach().cpu().numpy()).astype(np.float32)
    else:
        # Depth Anything 3 is added in Milestone 3 (needs metres = output * focal / 300).
        raise NotImplementedError(f"Depth model not supported yet: {model}")
    if d.shape != rgb.shape[:2]:
        d = cv2.resize(d, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    return d


def cache_path(model: str, seq: str, frame: str) -> Path:
    return DEPTH_DIR / short_name(model) / f"{seq}_{frame}.npz"


def save_depth(path: Path, depth: np.ndarray) -> None:
    """Save a depth map at half size in float16, about 10 times smaller.

    Depth Anything works on images about 518 pixels tall, so half of 1200 keeps all its detail,
    and float16 rounds depth by under 0.05%.
    """
    h, w = depth.shape
    small = cv2.resize(depth, (w // 2, h // 2), interpolation=cv2.INTER_AREA).astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, depth=small, full_shape=np.array([h, w]))


def load_depth(path: Path) -> np.ndarray:
    """Read a saved depth map as float32 metres at full image size. Also reads older full-size files."""
    f = np.load(path)
    d = f["depth"].astype(np.float32)
    if "full_shape" in f:
        h, w = f["full_shape"]
        d = cv2.resize(d, (int(w), int(h)), interpolation=cv2.INTER_LINEAR)
    return d


def cached_depth(rgb: np.ndarray, model: str, seq: str, frame: str) -> np.ndarray:
    """Read the saved depth map if there is one, otherwise predict it and save it."""
    path = cache_path(model, seq, frame)
    if path.exists():
        return load_depth(path)
    d = predict_depth(rgb, model)
    save_depth(path, d)
    return d

"""Compare camera depth with LiDAR, and decide per patch which sensor to trust.

Decision codes (later rules override earlier ones):
    0 unknown      fewer than min_points LiDAR points
    1 trust both   difference <= disagree_limit
    2 trust LiDAR  difference >  disagree_limit
    3 slow down    LiDAR scatter > scatter_limit
    4 avoid        most of the patch is WATER
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import CLASSES, FIRM, GROUND, PLANTS, WATER
from .scatter import lidar_scatter

UNKNOWN, TRUST_BOTH, TRUST_LIDAR, SLOW_DOWN, AVOID = 0, 1, 2, 3, 4
NAMES = ["unknown", "trust both", "trust LiDAR", "slow down", "avoid (water)"]
# RGBA per decision code: none, green, blue, orange, red
COLORS = np.array([[0, 0, 0, 0], [40, 180, 90, 110], [40, 110, 230, 130],
                   [255, 150, 20, 130], [225, 40, 40, 140]]) / 255


def fit_scale(lidar: np.ndarray, camera: np.ndarray, label: np.ndarray, cfg: dict) -> tuple[float, int]:
    """One scale number per frame: median of lidar / camera on FIRM and GROUND points nearby.

    Returns (scale, points used). Scale is NaN if there are too few points, so the frame is skipped.
    """
    ref = np.isin(label, FIRM + GROUND) & (lidar < cfg["scale_fix"]["max_depth"]) & (camera > 0)
    n = int(ref.sum())
    if n < cfg["scale_fix"]["min_points"]:
        return float("nan"), n
    return float(np.median(lidar[ref] / camera[ref])), n


def compare(cam: np.ndarray, labels: np.ndarray, uv: np.ndarray, z: np.ndarray, cfg: dict) -> tuple[pd.DataFrame, float]:
    """One row per LiDAR point: LiDAR depth, camera depth before and after the scale fix, difference."""
    px, py = uv[:, 0].astype(int), uv[:, 1].astype(int)
    d = pd.DataFrame({"lidar": z, "camera_raw": cam[py, px], "label": labels[py, px]})
    scale, _ = fit_scale(d.lidar.to_numpy(), d.camera_raw.to_numpy(), d.label.to_numpy(), cfg)
    d["camera"] = d.camera_raw * scale
    d["diff_m"] = (d.camera - d.lidar).abs()
    d["diff_pct"] = 100 * d.diff_m / d.lidar
    d["diff_pct_raw"] = 100 * (d.camera_raw - d.lidar).abs() / d.lidar
    d["terrain"] = d.label.map(CLASSES)
    # LiDAR judges the camera fairly only on FIRM and GROUND surfaces, minus WATER. On plants and water
    # a difference is a disagreement, not a camera error; on sky or void it is an edge or label error.
    d["lidar_fair_judge"] = d.label.isin(FIRM + GROUND) & ~d.label.isin(WATER)
    d["distance"] = pd.cut(d.lidar, cfg["distance_bins"], labels=cfg["distance_names"])
    return d, scale


def summarise(d: pd.DataFrame, by: str, min_points: int = 1) -> pd.DataFrame:
    """Median difference per group, before and after the scale fix."""
    g = d.groupby(by, observed=True)
    out = g.agg(points=("lidar", "size"),
                median_diff_m=("diff_m", "median"),
                median_diff_pct_before_scale=("diff_pct_raw", "median"),
                median_diff_pct=("diff_pct", "median"))
    if by == "terrain":  # on PLANTS and WATER, a difference is a disagreement, not a camera error
        out["lidar_fair_judge"] = g["lidar_fair_judge"].first()
    return out[out.points >= min_points].round(3)


def per_frame_summary(d: pd.DataFrame, by: str, min_points: int = 20) -> pd.DataFrame:
    """Each frame counts once: median inside each frame first, then the median across frames.

    Groups with fewer than min_points LiDAR points in a frame are ignored.
    `d` needs columns seq, frame, `by`, diff_m, diff_pct, diff_pct_raw.
    """
    g = d.groupby(["seq", "frame", by], observed=True)
    f = g[["diff_m", "diff_pct", "diff_pct_raw"]].median()
    f = f[g.size() >= min_points].reset_index()
    out = f.groupby(by, observed=True).agg(frames=("frame", "size"),
                                           recordings=("seq", "nunique"),
                                           median_diff_m=("diff_m", "median"),
                                           median_diff_pct_before_scale=("diff_pct_raw", "median"),
                                           median_diff_pct=("diff_pct", "median"))
    if by == "terrain":  # on PLANTS and WATER, a difference is a disagreement, not a camera error
        out["lidar_fair_judge"] = d.groupby(by, observed=True)["lidar_fair_judge"].first()
    return out.round(3)


def _blocks(a: np.ndarray, patch: int) -> np.ndarray:
    """Cut an (h, w) array into (H, W, patch*patch) blocks."""
    H, W = a.shape[0] // patch, a.shape[1] // patch
    return a[:H * patch, :W * patch].reshape(H, patch, W, patch).transpose(0, 2, 1, 3).reshape(H, W, -1)


def patch_labels(labels: np.ndarray, patch: int) -> np.ndarray:
    """The most common terrain ID in each patch."""
    b = _blocks(labels, patch)
    return np.apply_along_axis(lambda x: np.bincount(x).argmax(), 2, b)


def water_fraction(labels: np.ndarray, patch: int) -> np.ndarray:
    """Share of each patch's pixels that are WATER (water or puddle)."""
    return np.isin(_blocks(labels, patch), WATER).mean(axis=2)


def patch_camera_depth(cam: np.ndarray, uv: np.ndarray, patch: int, shape: tuple[int, int]) -> np.ndarray:
    """Median camera depth at the LiDAR pixels inside each patch, so both sensors are compared at the same spots."""
    H, W = shape
    seen = cam[uv[:, 1].astype(int), uv[:, 0].astype(int)]
    r, c = (uv[:, 1] // patch).astype(int), (uv[:, 0] // patch).astype(int)
    out = np.full((H, W), np.nan)
    for i, j in set(zip(r.tolist(), c.tolist())):
        out[i, j] = np.median(seen[(r == i) & (c == j)])
    return out


def decide(count: np.ndarray, difference: np.ndarray, scatter: np.ndarray, water: np.ndarray, cfg: dict) -> np.ndarray:
    """Apply the decision rules in order. Later rules override earlier ones."""
    out = np.full(count.shape, UNKNOWN, int)
    ok = count >= cfg["min_points"]
    with np.errstate(invalid="ignore"):
        out[ok & (difference <= cfg["disagree_limit"])] = TRUST_BOTH
        out[ok & (difference > cfg["disagree_limit"])] = TRUST_LIDAR
        out[ok & (scatter > cfg["scatter_limit"])] = SLOW_DOWN
    out[water > cfg["water_fraction"]] = AVOID
    return out


def trust_map(cam_scaled: np.ndarray, labels: np.ndarray, uv: np.ndarray, z: np.ndarray, cfg: dict) -> dict:
    """Everything known about each patch, plus its decision code."""
    h, w = labels.shape
    p = cfg["patch"]
    count, lidar_d, scatter = lidar_scatter(uv, z, p, w, h, cfg["min_points"])
    cam_d = patch_camera_depth(cam_scaled, uv, p, count.shape)
    difference = np.abs(cam_d - lidar_d) / lidar_d
    water = water_fraction(labels, p)
    return {"codes": decide(count, difference, scatter, water, cfg), "terrain": patch_labels(labels, p),
            "count": count, "lidar_depth": lidar_d, "camera_depth": cam_d, "difference": difference,
            "scatter": scatter, "water": water}


def live_trust_map(cam_raw: np.ndarray, uv: np.ndarray, z: np.ndarray, shape: tuple[int, int], cfg: dict) -> dict:
    """Trust map with no terrain labels, as on a real robot (used by the ROS 2 node and the video).

    Two differences from trust_map():
    - The scale fix uses nearby LiDAR points in smooth patches (scatter <= limit) instead of FIRM/GROUND labels.
    - There is no water rule: finding water needs a terrain model, so code 4 never appears.
    """
    h, w = shape
    p, sf = cfg["patch"], cfg["scale_fix"]
    count, lidar_d, scatter = lidar_scatter(uv, z, p, w, h, cfg["min_points"])
    H, W = count.shape
    r = np.minimum(uv[:, 1] // p, H - 1).astype(int)
    c = np.minimum(uv[:, 0] // p, W - 1).astype(int)
    cam_at = cam_raw[uv[:, 1].astype(int), uv[:, 0].astype(int)]
    with np.errstate(invalid="ignore"):
        ref = (scatter[r, c] <= cfg["scatter_limit"]) & (z < sf["max_depth"]) & (cam_at > 0)
    scale = float(np.median(z[ref] / cam_at[ref])) if ref.sum() >= sf["min_points"] else float("nan")
    cam_d = patch_camera_depth(cam_raw * scale, uv, p, count.shape)
    difference = np.abs(cam_d - lidar_d) / lidar_d
    codes = decide(count, difference, scatter, np.zeros(count.shape), cfg)
    return {"codes": codes, "count": count, "lidar_depth": lidar_d, "camera_depth": cam_d,
            "difference": difference, "scatter": scatter, "scale": scale, "scale_points": int(ref.sum())}


def draw_trust(rgb: np.ndarray, codes: np.ndarray, patch: int) -> np.ndarray:
    """The photo with each patch tinted by its decision (RGB uint8). No matplotlib needed."""
    H, W = codes.shape
    rgba = np.kron(COLORS[codes].transpose(2, 0, 1), np.ones((patch, patch))).transpose(1, 2, 0)
    out = rgb[:H * patch, :W * patch].astype(np.float32) / 255
    a = rgba[..., 3:]
    return ((out * (1 - a) + rgba[..., :3] * a) * 255).astype(np.uint8)


def scatter_auc(scatter: np.ndarray, terrain: np.ndarray) -> float:
    """How well LiDAR scatter alone separates PLANTS from FIRM and GROUND patches (no training)."""
    known = ~np.isnan(scatter)
    plants = np.isin(terrain, PLANTS)
    use = known & (plants | np.isin(terrain, FIRM + GROUND))
    return float(roc_auc_score(plants[use], scatter[use]))


def scatter_by_terrain(scatter: np.ndarray, terrain: np.ndarray) -> pd.DataFrame:
    """Number of patches and median scatter for each terrain."""
    known = ~np.isnan(scatter)
    rows = [{"terrain": CLASSES.get(int(k), str(k)), "patches": int((known & (terrain == k)).sum()),
             "median_scatter": round(float(np.median(scatter[known & (terrain == k)])), 4)}
            for k in np.unique(terrain[known])]
    return pd.DataFrame(rows).sort_values("median_scatter").reset_index(drop=True)

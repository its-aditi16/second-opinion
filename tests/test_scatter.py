"""LiDAR scatter: synthetic sanity checks and the measured example-frame values."""
import numpy as np

from secondopinion.data import CLASSES
from secondopinion.scatter import lidar_scatter
from secondopinion.trust import patch_labels, scatter_auc, scatter_by_terrain

NAME_TO_ID = {v: k for k, v in CLASSES.items()}


def _pixels(n=200, patch=40, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, patch - 1e-6, size=(n, 2)), rng


def test_flat_tilted_surface_has_no_scatter():
    """On any plane, 1/depth is linear in the pixel position, so the plane fit leaves nothing over."""
    uv, _ = _pixels()
    inv = 0.10 + 0.003 * uv[:, 0] - 0.002 * uv[:, 1]   # a tilted plane seen by a camera
    _, _, scatter = lidar_scatter(uv, 1 / inv, 40, 40, 40)
    assert scatter[0, 0] < 1e-6


def test_random_depths_have_high_scatter():
    uv, rng = _pixels()
    z = rng.uniform(2, 30, size=len(uv))
    _, _, scatter = lidar_scatter(uv, z, 40, 40, 40)
    assert scatter[0, 0] > 0.2


def test_too_few_points_gives_nan():
    uv, _ = _pixels(n=5)
    count, depth, scatter = lidar_scatter(uv, np.full(5, 10.0), 40, 40, 40)
    assert count[0, 0] == 5 and np.isnan(scatter[0, 0]) and np.isnan(depth[0, 0])


def test_scatter_auc_on_example(frame, cfg):
    _, _, scatter = lidar_scatter(frame["uv"], frame["z"], cfg["patch"], frame["w"], frame["h"])
    terrain = patch_labels(frame["labels"], cfg["patch"])
    assert abs(scatter_auc(scatter, terrain) - 0.88) <= 0.02


def test_puddle_scatter_below_bush(frame, cfg):
    _, _, scatter = lidar_scatter(frame["uv"], frame["z"], cfg["patch"], frame["w"], frame["h"])
    t = scatter_by_terrain(scatter, patch_labels(frame["labels"], cfg["patch"])).set_index("terrain")
    assert t.loc["puddle", "median_scatter"] < t.loc["bush", "median_scatter"]

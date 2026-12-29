"""Shared test data: the RELLIS-3D example frame, projected once."""
import numpy as np
import pytest

from secondopinion.data import (example_paths, load_config, load_labels, load_point_labels,
                                load_points)
from secondopinion.geometry import load_camera, load_lidar_to_cam, project


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def frame(cfg):
    p = example_paths(cfg)
    if not p["lidar"].exists():
        pytest.skip("Example frame missing. Fetch it with the git sparse-checkout command in the README.")
    labels = load_labels(p["labels"])
    points = load_points(p["lidar"])
    K, dist = load_camera(p["camera_info"])
    T = load_lidar_to_cam(p["transforms"])
    h, w = labels.shape
    uv, z, idx = project(points, T, K, dist, w, h)
    return {"labels": labels, "points": points, "point_labels": load_point_labels(p["lidar_labels"]),
            "uv": uv, "z": z, "idx": idx, "w": w, "h": h}

"""Projection checks against values measured on the example frame (SPEC section 10)."""
import numpy as np


def test_points_inside_image(frame):
    assert abs(len(frame["uv"]) - 7599) <= 20


def test_depth_range(frame):
    assert abs(frame["z"].min() - 4.46) <= 0.05
    assert abs(frame["z"].max() - 49.39) <= 0.05


def test_image_label_matches_lidar_label(frame):
    """If calibration is right, the pixel a point lands on has the same terrain as the point itself."""
    uv = frame["uv"].astype(int)
    pixel = frame["labels"][uv[:, 1], uv[:, 0]]
    point = frame["point_labels"][frame["idx"]]
    keep = (pixel != 0) & (point != 0)
    agree = float(np.mean(pixel[keep] == point[keep]))
    assert agree > 0.75, agree
    assert abs(agree - 0.79) < 0.03, agree

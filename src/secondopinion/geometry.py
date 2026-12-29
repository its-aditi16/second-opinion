"""Calibration and projection: put LiDAR points onto the camera image.

Verified on RELLIS-3D frame 000104 (SPEC section 7). Change only if a test proves it wrong.
"""
import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def load_camera(path) -> tuple[np.ndarray, np.ndarray]:
    """Intrinsics: camera matrix K (3x3) and the 5 lens distortion values."""
    c = yaml.safe_load(open(path))
    K = np.array(c["camera_matrix"]["data"], float).reshape(3, 3)
    dist = np.array(c["distortion_coefficients"]["data"], float)
    return K, dist


def load_lidar_to_cam(path) -> np.ndarray:
    """Extrinsics: 4x4 transform that moves LiDAR points into the camera frame."""
    d = yaml.safe_load(open(path))["os1_cloud_node-pylon_camera_node"]
    q, t = d["q"], d["t"]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    T[:3, 3] = [t["x"], t["y"], t["z"]]
    return np.linalg.inv(T)  # the file stores camera->LiDAR; we need LiDAR->camera


def to_camera(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Move LiDAR points into camera coordinates: x = right, y = down, z = forward."""
    return points @ T[:3, :3].T + T[:3, 3]


def project(points, T, K, dist, w, h) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return pixels (u, v), depth in metres, and the indices of points inside the image."""
    pc = points @ T[:3, :3].T + T[:3, 3]
    z = pc[:, 2]
    real = np.linalg.norm(points, axis=1) > 0.5  # (0,0,0) means the beam never came back
    # Cut to the camera's view first: lens distortion maths breaks far outside it
    x, y = pc[:, 0] / np.maximum(z, 1e-6), pc[:, 1] / np.maximum(z, 1e-6)
    near_view = real & (z > 0.5) & (np.abs(x) < 0.6 * w / K[0, 0]) & (np.abs(y) < 0.7 * h / K[1, 1])
    idx = np.where(near_view)[0]
    uv, _ = cv2.projectPoints(pc[idx].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
    uv = uv.reshape(-1, 2)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
    return uv[ok], z[idx][ok], idx[ok]

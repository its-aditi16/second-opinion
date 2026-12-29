"""LiDAR reliability: how messy is the LiDAR depth inside each image patch?

Any flat surface, at any slope, makes 1/depth change linearly across the image.
So we fit a plane to 1/depth in each patch and measure what is left over.
Solid things leave almost nothing. Bushes and trees leave a lot.

Verified on RELLIS-3D frame 000104 (SPEC section 7). Change only if a test proves it wrong.
"""
import numpy as np


def lidar_scatter(uv, z, patch, w, h, min_pts=6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per patch: point count, median depth, and leftover error after fitting a plane to 1/depth."""
    H, W = h // patch, w // patch
    count, depth = np.zeros((H, W), int), np.full((H, W), np.nan)
    scatter = np.full((H, W), np.nan)
    r, c = (uv[:, 1] // patch).astype(int), (uv[:, 0] // patch).astype(int)
    for i in range(H):
        for j in range(W):
            m = (r == i) & (c == j)
            count[i, j] = m.sum()
            if count[i, j] < min_pts:
                continue
            A = np.c_[(uv[m] - uv[m].mean(0)) / patch, np.ones(m.sum())]
            inv = 1.0 / z[m]
            coef, *_ = np.linalg.lstsq(A, inv, rcond=None)
            left_over = np.abs(inv - A @ coef) / np.median(inv)
            depth[i, j], scatter[i, j] = np.median(z[m]), np.percentile(left_over, 80)
    return count, depth, scatter

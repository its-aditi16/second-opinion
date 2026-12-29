"""Depth cache: the smaller saved format must give back almost the same depth."""
import numpy as np

from secondopinion.depth import load_depth, save_depth


def test_saved_depth_round_trip(tmp_path):
    yy, xx = np.mgrid[0:1200, 0:1920].astype(np.float32)
    depth = 4 + 45 * (1 - yy / 1200) + 2 * np.sin(xx / 50)   # smooth, 4 to 51 m
    save_depth(tmp_path / "d.npz", depth)
    back = load_depth(tmp_path / "d.npz")
    assert back.shape == depth.shape and back.dtype == np.float32
    assert np.median(np.abs(back - depth) / depth) < 0.001


def test_reads_old_full_size_files(tmp_path):
    depth = np.full((12, 16), 7.5, np.float32)
    np.savez_compressed(tmp_path / "old.npz", depth=depth)
    assert np.array_equal(load_depth(tmp_path / "old.npz"), depth)

"""Decision rules: each one gives the right code, and water overrides everything."""
import numpy as np

from secondopinion.trust import (AVOID, SLOW_DOWN, TRUST_BOTH, TRUST_LIDAR, UNKNOWN, decide,
                                 fit_scale, water_fraction)


def _one(cfg, count=10, difference=0.05, scatter=0.005, water=0.0):
    a = lambda x: np.array([[x]], float)
    return int(decide(np.array([[count]]), a(difference), a(scatter), a(water), cfg)[0, 0])


def test_unknown_when_too_few_points(cfg):
    assert _one(cfg, count=5) == UNKNOWN


def test_trust_both_when_sensors_agree(cfg):
    assert _one(cfg, difference=0.15) == TRUST_BOTH   # 15% or less


def test_trust_lidar_when_sensors_differ(cfg):
    assert _one(cfg, difference=0.16) == TRUST_LIDAR


def test_slow_down_when_lidar_is_messy(cfg):
    assert _one(cfg, difference=0.05, scatter=0.03) == SLOW_DOWN
    assert _one(cfg, difference=0.50, scatter=0.03) == SLOW_DOWN


def test_water_overrides_everything(cfg):
    for kw in [dict(count=0), dict(difference=0.05), dict(difference=0.5), dict(scatter=0.5)]:
        assert _one(cfg, water=0.9, **kw) == AVOID
    assert _one(cfg, water=0.4) == TRUST_BOTH   # water must be most of the patch


def test_water_fraction():
    labels = np.zeros((40, 80), np.uint8)
    labels[:, :30] = 31          # puddle covers 30 of the 40 columns in the first patch
    f = water_fraction(labels, 40)
    assert f.shape == (1, 2) and abs(f[0, 0] - 0.75) < 1e-9 and f[0, 1] == 0


def test_scale_fix_needs_enough_points(cfg):
    lidar, label = np.full(49, 10.0), np.full(49, 3)
    assert np.isnan(fit_scale(lidar, lidar / 2, label, cfg)[0])
    lidar, label = np.full(50, 10.0), np.full(50, 3)
    assert fit_scale(lidar, lidar / 2, label, cfg)[0] == 2.0


def test_scale_fix_ignores_plants_and_far_points(cfg):
    lidar = np.r_[np.full(60, 10.0), np.full(60, 10.0), np.full(60, 40.0)]
    camera = np.r_[np.full(60, 5.0), np.full(60, 1.0), np.full(60, 1.0)]
    label = np.r_[np.full(60, 3), np.full(60, 19), np.full(60, 3)]   # grass, bush, far grass
    assert fit_scale(lidar, camera, label, cfg)[0] == 2.0


def test_live_trust_map_needs_no_labels(frame, cfg):
    """The robot version: scale from smooth nearby LiDAR, never the water code, same decisions otherwise."""
    from secondopinion.trust import draw_trust, live_trust_map
    cam = np.full((frame["h"], frame["w"]), 10.0, np.float32)   # camera says everything is 10 m away
    tm = live_trust_map(cam, frame["uv"], frame["z"], (frame["h"], frame["w"]), cfg)
    assert tm["scale_points"] >= cfg["scale_fix"]["min_points"]
    assert 0.3 < tm["scale"] < 2.5                   # median nearby LiDAR depth / 10 m
    assert AVOID not in tm["codes"]
    assert SLOW_DOWN in tm["codes"] and TRUST_LIDAR in tm["codes"]
    rgb = np.zeros((frame["h"], frame["w"], 3), np.uint8)
    assert draw_trust(rgb, tm["codes"], cfg["patch"]).shape == rgb.shape

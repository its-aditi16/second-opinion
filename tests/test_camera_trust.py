"""Camera-only trust model: inputs come from the camera only, and splits never leak a recording."""
import numpy as np
import pandas as pd

from secondopinion.camera_trust import FEATURES, camera_features, fair_patches, leave_one_recording_out


def test_inputs_are_camera_only():
    """Nothing that comes from LiDAR or hand-made labels may be an input, for any model."""
    from secondopinion.camera_trust import models
    forbidden = {"lidar_depth", "scatter", "count", "difference", "label", "water", "code", "terrain"}
    assert not forbidden & set(FEATURES)
    for _, inputs in models().values():
        assert set(inputs) <= set(FEATURES)


def test_features_on_a_flat_wall():
    rgb = np.full((80, 120, 3), 128, np.uint8)
    depth = np.full((80, 120), 10.0, np.float32)
    f = camera_features(rgb, depth, 40)
    assert set(f) == set(FEATURES)
    assert all(v.shape == (2, 3) for v in f.values())
    assert np.allclose(f["log_depth"], np.log(10))
    assert np.allclose(f["depth_variation"], 0) and np.allclose(f["depth_edges"], 0)
    assert np.allclose(f["contrast"], 0) and np.allclose(f["texture"], 0)
    assert np.allclose(f["row"][:, 0], [0.25, 0.75])


def test_depth_edge_is_found():
    rgb = np.zeros((40, 80, 3), np.uint8)
    depth = np.full((40, 80), 5.0, np.float32)
    depth[:, 60:] = 40.0                       # a depth jump inside the second patch only
    f = camera_features(rgb, depth, 40)
    assert f["depth_edges"][0, 0] == 0 and f["depth_edges"][0, 1] > 0


def test_fair_patches(cfg):
    p = pd.DataFrame({"label": [3, 19, 31, 3, 3, 33],          # grass, bush, puddle, grass, grass, mud
                      "water": [0, 0, 1, 0, 0.8, 0], "scatter": [0.01, 0.01, 0.01, 0.05, 0.01, 0.0],
                      "difference": [0.1, 0.1, 0.1, 0.1, 0.1, np.nan]})
    assert fair_patches(p, cfg).tolist() == [True, False, False, False, False, False]


def test_leave_one_recording_out_reports_every_recording():
    rng = np.random.default_rng(0)
    n = 600
    d = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    d["seq"] = np.repeat(["00000", "00001", "00002"], n // 3)
    d["wrong"] = (d.log_depth + 0.5 * rng.normal(size=n) > 0.5).astype(int)
    r = leave_one_recording_out(d)
    assert sorted(r.held_out.unique()) == ["00000", "00001", "00002"]
    assert set(r.method) == {"simple rule (farther = wronger)", "logistic regression", "gradient boosting",
                             "gradient boosting, no row"}
    assert (r.auc > 0.7).all()            # the target depends on log_depth, so every method finds it


def test_predict_patches_gives_a_probability_per_patch():
    from sklearn.linear_model import LogisticRegression
    from secondopinion.camera_trust import FEATURES_NO_ROW, predict_patches
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(200, len(FEATURES_NO_ROW))), columns=FEATURES_NO_ROW)
    model = LogisticRegression().fit(X, (X.log_depth > 0).astype(int))
    rgb = rng.integers(0, 255, (80, 120, 3), dtype=np.uint8)
    depth = rng.uniform(2, 40, (80, 120)).astype(np.float32)
    p = predict_patches(rgb, depth, model, FEATURES_NO_ROW, 40)
    assert p.shape == (2, 3) and ((p >= 0) & (p <= 1)).all()

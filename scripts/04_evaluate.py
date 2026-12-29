"""Milestone 2, step 3: evaluate SecondOpinion on every downloaded frame.

Needs data/frames.csv (02_download.py) and the cached depth maps (03_predict_depth.py).
Writes CSV tables, charts and a few trust maps to results/. Every number is per frame
first, then across frames, so each frame counts once.

Usage (from the repo root):
    python scripts/04_evaluate.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from secondopinion import plots
from secondopinion.data import (CLASSES, DATA, FIRM, GROUND, PLANTS, ROOT, calib_paths, load_config,
                                load_frames, load_image, load_labels, load_points)
from secondopinion.depth import cache_path, load_depth
from secondopinion.geometry import load_camera, load_lidar_to_cam, project, to_camera
from secondopinion.trust import AVOID, NAMES, compare, fit_scale, live_trust_map, per_frame_summary, trust_map

RESULTS = ROOT / "results"


def auc_row(scope: str, p: pd.DataFrame) -> dict:
    """Scatter AUC, PLANTS against FIRM and GROUND patches."""
    keep = p.label.isin(PLANTS + FIRM + GROUND)
    y = p.label[keep].isin(PLANTS)
    auc = roc_auc_score(y, p.scatter[keep]) if y.nunique() == 2 else np.nan
    return {"scope": scope, "frames": p.groupby(["seq", "frame"]).ngroups,
            "plant_patches": int(y.sum()), "firm_ground_patches": int((~y).sum()), "auc": round(float(auc), 4)}


def main() -> None:
    cfg = load_config()
    frames = load_frames()
    calib = {}
    for seq in frames.seq.unique():
        cam, tf = calib_paths(seq)
        calib[seq] = (*load_camera(cam), load_lidar_to_cam(tf))

    point_rows, patch_rows, scale_rows, skipped, examples = [], [], [], [], []
    for n, f in enumerate(frames.itertuples(), 1):
        depth_file = cache_path(cfg["depth_model"], f.seq, f.frame)
        if not depth_file.exists():
            skipped.append({"seq": f.seq, "frame": f.frame, "reason": "no depth map (run 03_predict_depth.py)"})
            continue
        labels, points = load_labels(ROOT / f.lab), load_points(ROOT / f.pts)
        K, dist, T = calib[f.seq]
        h, w = labels.shape
        uv, z, idx = project(points, T, K, dist, w, h)
        cam = load_depth(depth_file)
        if cam.shape != labels.shape:
            skipped.append({"seq": f.seq, "frame": f.frame, "reason": f"depth shape {cam.shape} != image {labels.shape}"})
            continue
        d, scale = compare(cam, labels, uv, z, cfg)
        _, n_ref = fit_scale(d.lidar.to_numpy(), d.camera_raw.to_numpy(), d.label.to_numpy(), cfg)
        if np.isnan(scale):
            skipped.append({"seq": f.seq, "frame": f.frame,
                            "reason": f"too few FIRM/GROUND points under {cfg['scale_fix']['max_depth']} m "
                                      f"for the scale fix ({n_ref} < {cfg['scale_fix']['min_points']})"})
            continue
        scale_rows.append({"seq": f.seq, "frame": f.frame, "scale": scale, "scale_points": n_ref, "lidar_points": len(z)})
        point_rows.append(d.assign(seq=f.seq, frame=f.frame))

        tm = trust_map(cam * scale, labels, uv, z, cfg)
        ok = tm["count"] >= cfg["min_points"]
        patch_rows.append(pd.DataFrame({
            "seq": f.seq, "frame": f.frame, "row": np.nonzero(ok)[0], "col": np.nonzero(ok)[1],
            "label": tm["terrain"][ok], "count": tm["count"][ok], "scatter": tm["scatter"][ok],
            "difference": tm["difference"][ok], "lidar_depth": tm["lidar_depth"][ok],
            "water": tm["water"][ok], "code": tm["codes"][ok]}))
        scale_rows[-1].update({NAMES[k]: int((tm["codes"] == k).sum()) for k in range(5)})
        # The robot version (no terrain labels, as in the ROS 2 node): how close is it to the labelled one?
        live = live_trust_map(cam, uv, z, labels.shape, cfg)
        same = (tm["codes"] > 0) & (tm["codes"] != AVOID)
        scale_rows[-1].update({"live_scale": live["scale"],
                               "live_same_decision": float((live["codes"][same] == tm["codes"][same]).mean())})

        g = frames[frames.seq == f.seq]
        if f.frame == g.frame.iloc[len(g) // 2]:  # save a trust map for one frame per recording
            examples.append(f.frame)
            out = RESULTS / "trust_maps"
            out.mkdir(parents=True, exist_ok=True)
            image = load_image(ROOT / f.img)
            plots.trust_overlay(image, tm["codes"], cfg["patch"], out / f"{f.seq}_{f.frame}.png")
            plots.bev(to_camera(points[idx], T), uv, tm["codes"], cfg["patch"], out / f"{f.seq}_{f.frame}_bev.png")
        if n % 10 == 0 or n == len(frames):
            print(f"  {n}/{len(frames)}")

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(skipped, columns=["seq", "frame", "reason"]).to_csv(RESULTS / "skipped_frames.csv", index=False)
    if not point_rows:
        sys.exit(f"No frames could be evaluated. See {RESULTS / 'skipped_frames.csv'}")

    P, S = pd.concat(point_rows, ignore_index=True), pd.concat(patch_rows, ignore_index=True)
    P.to_parquet(DATA / "points.parquet")      # kept out of git: large, and derived from the dataset
    S.to_parquet(DATA / "patches.parquet")
    scales = pd.DataFrame(scale_rows)
    scales.round(4).to_csv(RESULTS / "frames_used.csv", index=False)
    n_frames = len(scales)

    by_distance, by_terrain = per_frame_summary(P, "distance"), per_frame_summary(P, "terrain")
    by_distance.to_csv(RESULTS / "by_distance.csv")
    by_terrain.sort_values("median_diff_pct").to_csv(RESULTS / "by_terrain.csv")
    by_rec = pd.concat({s: per_frame_summary(P[P.seq == s], "distance") for s in sorted(P.seq.unique())},
                       names=["seq"])
    by_rec.to_csv(RESULTS / "by_distance_per_recording.csv")

    auc = pd.DataFrame([auc_row("all", S)] + [auc_row(s, g) for s, g in S.groupby("seq")])
    auc.to_csv(RESULTS / "scatter_auc.csv", index=False)

    # Median scatter per terrain: median inside each frame first, then across frames
    st = S.groupby(["seq", "frame", "label"]).scatter.median().reset_index()
    st = st.groupby("label").agg(frames=("frame", "size"), median_scatter=("scatter", "median")).round(4)
    st.index = st.index.map(lambda k: CLASSES.get(int(k), str(k)))
    st.index.name = "terrain"
    st.sort_values("median_scatter").to_csv(RESULTS / "scatter_by_terrain.csv")

    decisions = scales.groupby("seq")[NAMES].sum()
    decisions.loc["all"] = decisions.sum()
    (decisions.div(decisions.sum(axis=1), axis=0) * 100).round(1).to_csv(RESULTS / "decisions_by_recording_pct.csv")

    plots.chart_by_distance(by_distance, RESULTS / "by_distance.png", n_frames)
    plots.chart_by_terrain(by_terrain, RESULTS / "by_terrain.png", n_frames)

    summary = {
        "frames_listed": int(len(frames)), "frames_used": n_frames, "frames_skipped": len(skipped),
        "recordings": int(scales.seq.nunique()),
        "frames_used_per_recording": scales.groupby("seq").size().to_dict(),
        "depth_model": cfg["depth_model"],
        "median_scale_fix": round(float(scales.scale.median()), 4),
        "scale_fix_per_recording": scales.groupby("seq").scale.median().round(4).to_dict(),
        "scatter_auc_all": float(auc.auc.iloc[0]),
        "scatter_auc_per_recording": dict(zip(auc.scope.iloc[1:], auc.auc.iloc[1:])),
        "no_labels_version": {
            "median_scale_ratio_to_labelled": round(float((scales.live_scale / scales.scale).median()), 4),
            "frames_with_scale_within_5pct": round(float(((scales.live_scale / scales.scale - 1).abs() <= 0.05).mean()), 4),
            "median_share_same_decision": round(float(scales.live_same_decision.median()), 4),
            "worst_share_same_decision": round(float(scales.live_same_decision.min()), 4)},
        "settings": {k: cfg[k] for k in ["patch", "min_points", "disagree_limit", "scatter_limit", "water_fraction"]},
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))

    pd.set_option("display.width", 160)
    print(f"\n{n_frames} frames used from {summary['recordings']} recordings, {len(skipped)} skipped")
    print("\nBy distance (each frame counts once):\n", by_distance.to_string())
    print("\nBy terrain:\n", by_terrain.sort_values("median_diff_pct").to_string())
    print("\nScatter AUC:\n", auc.to_string(index=False))
    print("\nScale fix per recording:", summary["scale_fix_per_recording"])
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()

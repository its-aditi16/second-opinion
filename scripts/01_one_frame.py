"""Milestone 1: run SecondOpinion on one frame and save every picture and table.

Usage (from the repo root):
    python scripts/01_one_frame.py                      # the RELLIS-3D example frame
    python scripts/01_one_frame.py --image ... --labels ... --lidar ... --camera-info ... --transforms ...
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from secondopinion import plots
from secondopinion.data import ROOT, example_paths, load_config, load_image, load_labels, load_points
from secondopinion.depth import cached_depth
from secondopinion.geometry import load_camera, load_lidar_to_cam, project, to_camera
from secondopinion.trust import NAMES, compare, scatter_auc, scatter_by_terrain, summarise, trust_map


def main() -> None:
    cfg = load_config()
    ex = example_paths(cfg)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default=ex["image"])
    ap.add_argument("--labels", default=ex["labels"])
    ap.add_argument("--lidar", default=ex["lidar"])
    ap.add_argument("--camera-info", default=ex["camera_info"])
    ap.add_argument("--transforms", default=ex["transforms"])
    ap.add_argument("--seq", default="example", help="recording name, used for the depth cache")
    ap.add_argument("--frame", default="000104", help="frame number, used for the depth cache")
    ap.add_argument("--out", default=ROOT / "results" / "one_frame")
    a = ap.parse_args()

    for p in [a.image, a.labels, a.lidar, a.camera_info, a.transforms]:
        if not Path(p).exists():
            sys.exit(f"Missing file: {p}\nFetch the example frame first (see README).")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    patch = cfg["patch"]

    # 1. Project LiDAR onto the photo
    image, labels, points = load_image(a.image), load_labels(a.labels), load_points(a.lidar)
    K, dist = load_camera(a.camera_info)
    T = load_lidar_to_cam(a.transforms)
    h, w = labels.shape
    uv, z, idx = project(points, T, K, dist, w, h)
    print(f"{len(uv)} LiDAR points land in the photo, from {z.min():.2f} m to {z.max():.2f} m")
    plots.lidar_overlay(image, uv, z, out / "lidar_overlay.png")

    # 2. Camera depth
    print(f"Camera depth: {cfg['depth_model']} (cached after the first run)")
    cam = cached_depth(image, cfg["depth_model"], a.seq, a.frame)
    plots.depth_image(cam, out / "camera_depth_raw.png", "Camera depth before the scale fix")

    # 3. Fix the scale and 4. compare
    d, scale = compare(cam, labels, uv, z, cfg)
    if np.isnan(scale):
        sys.exit("Skipped: too few FIRM/GROUND LiDAR points to fit the camera scale.")
    print(f"Scale fix: x{scale:.3f}")
    print(f"Median difference before scale fix: {d.diff_pct_raw.median():.1f}%   after: {d.diff_pct.median():.1f}%")
    by_distance, by_terrain = summarise(d, "distance"), summarise(d, "terrain")
    by_distance.to_csv(out / "comparison_by_distance.csv")
    by_terrain.to_csv(out / "comparison_by_terrain.csv")
    print("\nBy distance:\n", by_distance.to_string())
    print("\nBy terrain:\n", by_terrain.to_string())

    # 5. LiDAR scatter and 6. decide
    tm = trust_map(cam * scale, labels, uv, z, cfg)
    auc = scatter_auc(tm["scatter"], tm["terrain"])
    sc = scatter_by_terrain(tm["scatter"], tm["terrain"])
    sc.to_csv(out / "scatter_by_terrain.csv", index=False)
    print(f"\nScatter AUC, PLANTS vs FIRM+GROUND: {auc:.3f}")
    print(sc.to_string(index=False))

    codes = tm["codes"]
    np.savez_compressed(out / "trust_map.npz", **tm)
    plots.trust_overlay(image, codes, patch, out / "trust_map.png")
    plots.bev(to_camera(points[idx], T), uv, codes, patch, out / "bev.png")
    counts = {NAMES[k]: int((codes == k).sum()) for k in range(5)}
    print("\nPatches per decision:", counts)

    summary = {
        "frame": f"{a.seq}/{a.frame}", "depth_model": cfg["depth_model"],
        "points_in_image": int(len(uv)), "nearest_m": round(float(z.min()), 3), "farthest_m": round(float(z.max()), 3),
        "scale_fix": round(scale, 4),
        "median_diff_pct_before_scale": round(float(d.diff_pct_raw.median()), 2),
        "median_diff_pct_after_scale": round(float(d.diff_pct.median()), 2),
        "scatter_auc_plants_vs_firm_ground": round(auc, 4),
        "patches_per_decision": counts,
        "settings": {k: cfg[k] for k in ["patch", "min_points", "disagree_limit", "scatter_limit", "water_fraction"]},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()

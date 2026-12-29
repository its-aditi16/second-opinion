"""Milestone 2, step 1: download only the chosen frames, plus calibration.

Picks N frames per recording, spread evenly, keeping only frames that have a photo,
a label image and a LiDAR scan. Only those files are downloaded (the server allows
partial downloads), not the 25 GB archives.

Also saves one alignment picture per recording to results/alignment/ to check by eye,
and data/colab_bundle.zip for predicting depth in Colab.

Usage (from the repo root):
    python scripts/02_download.py                    # frames_per_recording from config.yaml
    python scripts/02_download.py --per-recording 60
"""
import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from secondopinion import plots
from secondopinion.data import (ARCHIVES, DATA, FRAMES_CSV, ROOT, calib_paths, choose_frames,
                                download_calibration, download_members, load_config, load_image,
                                load_points)
from secondopinion.geometry import load_camera, load_lidar_to_cam, project


def alignment_pictures(frames, out: Path) -> None:
    """One LiDAR-on-photo picture per recording, from the middle chosen frame."""
    out.mkdir(parents=True, exist_ok=True)
    for seq, g in frames.groupby("seq"):
        f = g.iloc[len(g) // 2]
        image, points = load_image(ROOT / f["img"]), load_points(ROOT / f["pts"])
        cam, tf = calib_paths(seq)
        K, dist = load_camera(cam)
        T = load_lidar_to_cam(tf)
        uv, z, _ = project(points, T, K, dist, image.shape[1], image.shape[0])
        plots.lidar_overlay(image, uv, z, out / f"{seq}_{f['frame']}.png",
                            title=f"Recording {seq}, frame {f['frame']}: {len(z)} LiDAR points")
        print(f"  alignment picture: recording {seq}, frame {f['frame']}, {len(z)} points")


def colab_bundle(path: Path) -> None:
    """The few files Colab needs to predict depth: code, settings and the frame list."""
    files = [ROOT / "config.yaml", FRAMES_CSV, ROOT / "scripts" / "03_predict_depth.py",
             *sorted((ROOT / "src" / "secondopinion").glob("*.py"))]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT).as_posix())
    print(f"Colab bundle: {path} ({path.stat().st_size // 1024} KB)")


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-recording", type=int, default=cfg["frames_per_recording"])
    a = ap.parse_args()

    print("Calibration ...")
    download_calibration()

    print("Reading the archive file lists (cached in data/index/) ...")
    frames = choose_frames(a.per_recording)
    for seq, g in frames.groupby("seq"):
        print(f"  recording {seq}: {g.available_in_seq.iloc[0]} complete frames, picked {len(g)}")

    for kind in ARCHIVES:
        print(f"Downloading {kind} ({len(frames)} files) ...")
        download_members(kind, frames[f"{kind}_member"].tolist())

    missing = [p for k in ARCHIVES for p in frames[k] if not (ROOT / p).exists()]
    if missing:
        sys.exit(f"{len(missing)} files failed to download, e.g. {missing[0]}. Stopping.")

    FRAMES_CSV.parent.mkdir(parents=True, exist_ok=True)
    frames.to_csv(FRAMES_CSV, index=False)
    print(f"{len(frames)} frames listed in {FRAMES_CSV}")

    print("Alignment pictures, one per recording: check each by eye!")
    alignment_pictures(frames, ROOT / "results" / "alignment")
    colab_bundle(DATA / "colab_bundle.zip")


if __name__ == "__main__":
    main()

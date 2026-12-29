"""Milestone 2, step 2: predict camera depth for every chosen frame and cache it.

Meant for Colab with a GPU (it also runs on a laptop, slowly). Reads data/frames.csv,
downloads any photos that are missing, and saves each depth map to
data/depth/<model>/<seq>_<frame>.npz. Speed per image and the device are saved to
data/depth/<model>/timing.csv.

Usage (from the repo root, or the unzipped Colab bundle):
    python scripts/03_predict_depth.py          # model from config.yaml
    python scripts/03_predict_depth.py --zip    # also zip the depth maps to bring back from Colab
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from secondopinion.data import DATA, ROOT, download_members, load_config, load_frames, load_image
from secondopinion.depth import DEPTH_DIR, cache_path, predict_depth, save_depth, short_name


def device_name() -> str:
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=cfg["depth_model"])
    ap.add_argument("--zip", action="store_true", help="zip data/depth/<model>/ when done")
    ap.add_argument("--limit", type=int, help="only this many frames, for a quick test")
    a = ap.parse_args()

    frames = load_frames()
    todo = frames[[not cache_path(a.model, r.seq, r.frame).exists() for r in frames.itertuples()]]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"{len(frames)} frames, {len(todo)} still need depth. Device: {device_name()}")

    missing = [m for m, p in zip(todo.img_member, todo.img) if not (ROOT / p).exists()]
    if missing:
        print(f"Downloading {len(missing)} photos ...")
        download_members("img", missing)

    rows, dev = [], device_name()
    for n, r in enumerate(todo.itertuples(), 1):
        rgb = load_image(ROOT / r.img)
        t = time.perf_counter()
        d = predict_depth(rgb, a.model)
        seconds = time.perf_counter() - t
        path = cache_path(a.model, r.seq, r.frame)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_depth(path, d)
        rows.append({"seq": r.seq, "frame": r.frame, "seconds": seconds, "device": dev})
        if n % 10 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)}  last image {seconds:.2f}s")

    if rows:
        timing = DEPTH_DIR / short_name(a.model) / "timing.csv"
        new = pd.DataFrame(rows)
        if timing.exists():
            new = pd.concat([pd.read_csv(timing, dtype={"seq": str, "frame": str}), new])
        new.to_csv(timing, index=False)
        # the first image includes loading the model, so leave it out of the speed
        speed = new.seconds.iloc[1:].median() if len(new) > 1 else new.seconds.median()
        print(f"Median time per image: {speed:.3f}s on {dev}")

    if a.zip:
        out = shutil.make_archive(str(DATA / f"depth_{short_name(a.model)}"), "zip", DEPTH_DIR, short_name(a.model))
        print(f"Zipped to {out}. Download it and unzip into data/depth/ on your laptop.")


if __name__ == "__main__":
    main()

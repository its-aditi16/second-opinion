"""Find, download and load RELLIS-3D frames, terrain IDs and settings."""
import io
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
CALIB = DATA / "calib"
FRAMES_CSV = DATA / "frames.csv"

BASE_URL = "https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/"
# kind -> (archive, pattern giving recording and frame number)
ARCHIVES = {
    "img": ("Rellis_3D_pylon_camera_node.zip", r"(\d{5})/pylon_camera_node/frame(\d+)-[^/]*\.jpg$"),
    "lab": ("Rellis_3D_pylon_camera_node_label_id.zip", r"(\d{5})/pylon_camera_node_label_id/frame(\d+)-[^/]*\.png$"),
    "pts": ("Rellis_3D_os1_cloud_node_kitti_bin.zip", r"(\d{5})/os1_cloud_node_kitti_bin/(\d+)\.bin$"),
}
CALIB_ARCHIVES = ["calibration/Rellis_3D_cam_intrinsic_20261222.zip",
                  "calibration/Rellis_3D_cam2lidar_20261222.zip"]

CLASSES = {0: "void", 3: "grass", 4: "tree", 5: "pole", 6: "water", 7: "sky", 8: "vehicle",
           9: "object", 10: "asphalt", 12: "building", 15: "log", 17: "person", 18: "fence",
           19: "bush", 23: "concrete", 27: "barrier", 31: "puddle", 33: "mud", 34: "rubble"}

FIRM = [5, 8, 9, 10, 12, 15, 17, 18, 23, 27, 33, 34]  # LiDAR is a fair judge of the camera
GROUND = [3, 10, 23, 31, 33]                           # roughly level, used to fit camera scale
PLANTS = [4, 19]                                       # LiDAR is unreliable
WATER = [6, 31]                                        # always avoid

EXAMPLE = {
    "image": "frame000104-1581624663_149.jpg",
    "labels": "frame000104-1581624663_149.png",
    "lidar": "000104.bin",
    "lidar_labels": "000104.label",
    "camera_info": "pylon_camera_info.yaml",
    "transforms": "transforms.yaml",
}


def load_config(path=ROOT / "config.yaml") -> dict:
    """Read config.yaml."""
    with open(path) as f:
        return yaml.safe_load(f)


def example_paths(cfg: dict) -> dict[str, Path]:
    """Paths of the RELLIS-3D example frame files."""
    folder = ROOT / cfg["example_dir"]
    return {k: folder / name for k, name in EXAMPLE.items()}


def load_image(path) -> np.ndarray:
    """Camera photo as RGB uint8 (H, W, 3)."""
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_labels(path) -> np.ndarray:
    """Terrain ID for every pixel (H, W)."""
    lab = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if lab is None:
        raise FileNotFoundError(path)
    return lab


def load_points(path) -> np.ndarray:
    """LiDAR scan as (N, 3) float64 x, y, z. Intensity is dropped. Empty beams are (0,0,0)."""
    return np.fromfile(path, np.float32).reshape(-1, 4)[:, :3].astype(float)


def load_point_labels(path) -> np.ndarray:
    """Terrain ID for every LiDAR point. The upper 16 bits are instance IDs, so mask them off."""
    return np.fromfile(path, np.uint32) & 0xFFFF


# ---------- Many frames (Milestone 2) ----------

def index_names(names: list[str], pattern: str) -> dict[str, dict[int, str]]:
    """Archive member names -> {recording: {frame number: member name}}."""
    found: dict[str, dict[int, str]] = defaultdict(dict)
    for n in names:
        m = re.search(pattern, n)
        if m:
            found[m.group(1)][int(m.group(2))] = n
    return found


def archive_names(kind: str, refresh: bool = False) -> list[str]:
    """Member names of one archive, read remotely once and saved to data/index/<kind>.txt."""
    path = DATA / "index" / f"{kind}.txt"
    if path.exists() and not refresh:
        return path.read_text().splitlines()
    from remotezip import RemoteZip
    with RemoteZip(BASE_URL + ARCHIVES[kind][0]) as z:
        names = z.namelist()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(names))
    return names


def complete_frames(tables: dict[str, dict[str, dict[int, str]]]) -> dict[str, list[int]]:
    """Per recording, the frame numbers that have a photo, a label image and a LiDAR scan."""
    seqs = sorted(set.intersection(*(set(t) for t in tables.values())))
    return {s: sorted(set.intersection(*(set(t[s]) for t in tables.values()))) for s in seqs}


def pick_evenly(frames: list[int], n: int) -> list[int]:
    """n frames spread evenly from the first to the last."""
    if not frames or n <= 0:
        return []
    idx = np.linspace(0, len(frames) - 1, min(n, len(frames))).round().astype(int)
    return [frames[i] for i in sorted(set(idx))]


def choose_frames(n_per_seq: int) -> pd.DataFrame:
    """The frames to use: n per recording, spread evenly, each with all three files."""
    tables = {k: index_names(archive_names(k), pat) for k, (_, pat) in ARCHIVES.items()}
    rows = []
    for seq, frames in complete_frames(tables).items():
        for f in pick_evenly(frames, n_per_seq):
            row = {"seq": seq, "frame": f"{f:06d}", "available_in_seq": len(frames)}
            for k in ARCHIVES:
                row[f"{k}_member"] = tables[k][seq][f]
                row[k] = (RAW / tables[k][seq][f]).relative_to(ROOT).as_posix()
            rows.append(row)
    return pd.DataFrame(rows)


def download_members(kind: str, members: list[str]) -> None:
    """Extract only these files from a remote archive into data/raw/. Skips files already there."""
    todo = [m for m in members if not (RAW / m).exists()]
    if not todo:
        return
    from remotezip import RemoteZip
    with RemoteZip(BASE_URL + ARCHIVES[kind][0]) as z:
        for m in todo:
            z.extract(m, RAW)


def download_calibration() -> None:
    """The small calibration archives: one camera file and one LiDAR-to-camera file per recording."""
    import requests
    for name in CALIB_ARCHIVES:
        r = requests.get(BASE_URL + name, timeout=60)
        r.raise_for_status()
        zipfile.ZipFile(io.BytesIO(r.content)).extractall(CALIB)


def calib_paths(seq: str) -> tuple[Path, Path]:
    """This recording's own camera file and transforms file. Never fall back to another recording's."""
    cam = CALIB / "Rellis-3D" / seq / "pylon_camera_info.yaml"
    tf = CALIB / "Rellis-3D" / seq / "transforms.yaml"
    for p in (cam, tf):
        if not p.exists():
            raise FileNotFoundError(f"Missing calibration for recording {seq}: {p}")
    return cam, tf


def load_frames() -> pd.DataFrame:
    """The chosen frame list written by scripts/02_download.py."""
    if not FRAMES_CSV.exists():
        raise FileNotFoundError(f"{FRAMES_CSV} not found. Run scripts/02_download.py first.")
    return pd.read_csv(FRAMES_CSV, dtype={"seq": str, "frame": str})

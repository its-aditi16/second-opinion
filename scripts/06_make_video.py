"""Milestone 5: demo video. Photo, trust map and view from above, side by side.

Reads a recording (ROS 1 .bag or ROS 2 bag folder) directly with the rosbags package, so ROS does
not need to be running. Each photo is matched to the LiDAR scan closest in time. Uses no terrain
labels (the robot's view), so the water rule is off.

Usage:
    python scripts/06_make_video.py --bag ~/secondopinion_data/bags/example_synced.bag
    python scripts/06_make_video.py --bag ... --frames 300 --fps 5     # 60 s of video
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
from rosbags.highlevel import AnyReader

from secondopinion.data import ROOT, calib_paths, load_config
from secondopinion.depth import predict_depth
from secondopinion.geometry import load_camera, load_lidar_to_cam, project, to_camera
from secondopinion.trust import COLORS, NAMES, draw_trust, live_trust_map

# OpenCV names Bayer patterns from a different starting pixel than ROS, so rggb maps to BayerBG
# (checked by eye on the RELLIS-3D recording: the other choice swaps red and blue).
BAYER = {"bayer_rggb8": cv2.COLOR_BayerBG2RGB, "bayer_bggr8": cv2.COLOR_BayerRG2RGB,
         "bayer_gbrg8": cv2.COLOR_BayerGR2RGB, "bayer_grbg8": cv2.COLOR_BayerGB2RGB}
PANEL_W, PANEL_H = 640, 400
POINT_TYPES = {7: np.float32, 8: np.float64}


def to_rgb(msg) -> np.ndarray:
    """Deserialized sensor_msgs/Image (or CompressedImage) -> RGB uint8."""
    if hasattr(msg, "format"):  # CompressedImage
        return cv2.cvtColor(cv2.imdecode(np.asarray(msg.data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    ch = 3 if msg.encoding in ("rgb8", "bgr8") else 1
    a = np.asarray(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
    a = a.reshape(msg.height, msg.width, ch) if ch == 3 else a.reshape(msg.height, msg.width)
    if msg.encoding == "rgb8":
        return a.copy()
    if msg.encoding == "bgr8":
        return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
    if msg.encoding in BAYER:
        return cv2.cvtColor(a, BAYER[msg.encoding])
    return cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)


def to_xyz(msg) -> np.ndarray:
    """Deserialized sensor_msgs/PointCloud2 -> (N, 3) float64."""
    f = {x.name: x for x in msg.fields}
    dt = np.dtype({"names": ["x", "y", "z"], "formats": [POINT_TYPES[f[k].datatype] for k in "xyz"],
                   "offsets": [f[k].offset for k in "xyz"], "itemsize": msg.point_step})
    p = np.frombuffer(np.asarray(msg.data, np.uint8).tobytes(), dt)
    xyz = np.column_stack([p["x"], p["y"], p["z"]]).astype(float)
    return xyz[np.isfinite(xyz).all(axis=1)]


def bev_panel(pc_cam: np.ndarray, uv: np.ndarray, codes: np.ndarray, patch: int, max_range: float = 40) -> np.ndarray:
    """Top-down view in camera coordinates (x right, z forward), points coloured by decision."""
    img = np.full((PANEL_H, PANEL_W, 3), 30, np.uint8)
    H, W = codes.shape
    zone = codes[np.minimum(uv[:, 1] // patch, H - 1).astype(int), np.minimum(uv[:, 0] // patch, W - 1).astype(int)]
    s = (PANEL_H - 20) / max_range                                   # pixels per metre
    px = (PANEL_W / 2 + pc_cam[:, 0] * s).astype(int)
    py = (PANEL_H - 10 - pc_cam[:, 2] * s).astype(int)
    for r in range(10, int(max_range) + 1, 10):                      # range rings every 10 m
        cv2.circle(img, (PANEL_W // 2, PANEL_H - 10), int(r * s), (70, 70, 70), 1, cv2.LINE_AA)
        cv2.putText(img, f"{r} m", (PANEL_W // 2 + 4, PANEL_H - 12 - int(r * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (150, 150, 150), 1, cv2.LINE_AA)
    ok = (px >= 0) & (px < PANEL_W) & (py >= 0) & (py < PANEL_H)
    for k in (0, 1, 2, 3):
        m = ok & (zone == k)
        col = (110, 110, 110) if k == 0 else tuple(int(v * 255) for v in COLORS[k][:3])
        for x, y in zip(px[m], py[m]):
            cv2.circle(img, (x, y), 2, col, -1)
    cv2.drawMarker(img, (PANEL_W // 2, PANEL_H - 10), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 14, 2)
    return img


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def legend_bar(codes: np.ndarray, k: int, n: int, t_bag: float) -> np.ndarray:
    bar = np.full((44, 3 * PANEL_W, 3), 15, np.uint8)
    x = 12
    for c in (1, 2, 3):
        cv2.rectangle(bar, (x, 12), (x + 20, 32), tuple(int(v * 255) for v in COLORS[c][:3]), -1)
        txt = f"{NAMES[c]} ({int((codes == c).sum())})"
        cv2.putText(bar, txt, (x + 28, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
        x += 40 + cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]
    note = f"water rule off (needs a terrain model) | t = {t_bag:5.1f} s | frame {k}/{n}"
    cv2.putText(bar, note, (x + 20, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 170, 170), 1, cv2.LINE_AA)
    return bar


def render(img_msg, cloud_msg, K, dist, T, cfg, k: int, n: int, t_bag: float) -> tuple[np.ndarray, float]:
    """One video frame: photo | trust map | view from above, plus a legend. Returns (frame, seconds)."""
    t0 = time.perf_counter()
    rgb, pts = to_rgb(img_msg), to_xyz(cloud_msg)
    h, w = rgb.shape[:2]
    uv, z, idx = project(pts, T, K, dist, w, h)
    tm = live_trust_map(predict_depth(rgb, cfg["depth_model"]), uv, z, (h, w), cfg)
    seconds = time.perf_counter() - t0
    photo = label(cv2.resize(rgb, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA), "Camera")
    trust = label(cv2.resize(draw_trust(rgb, tm["codes"], cfg["patch"]), (PANEL_W, PANEL_H),
                             interpolation=cv2.INTER_AREA), "Trust map")
    bev = label(bev_panel(to_camera(pts[idx], T), uv, tm["codes"], cfg["patch"]), "From above (LiDAR points)")
    frame = np.vstack([np.hstack([photo, trust, bev]), legend_bar(tm["codes"], k, n, t_bag)])
    return frame, seconds


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bag", required=True, type=Path)
    ap.add_argument("--image-topic", default="/pylon_camera_node/image_raw")
    ap.add_argument("--cloud-topic", default="/os1_cloud_node/points")
    ap.add_argument("--recording", default="00000", help="which recording's calibration to use")
    ap.add_argument("--frames", type=int, default=300, help="frames in the video, spread over the bag")
    ap.add_argument("--fps", type=float, default=5)
    ap.add_argument("--max-gap", type=float, default=0.05, help="max seconds between photo and scan")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "demo.mp4")
    a = ap.parse_args()

    cam_file, tf_file = calib_paths(a.recording)
    K, dist = load_camera(cam_file)
    T = load_lidar_to_cam(tf_file)

    with AnyReader([a.bag.expanduser()]) as reader:
        conns = {c.topic: c for c in reader.connections}
        for t in (a.image_topic, a.cloud_topic):
            if t not in conns:
                sys.exit(f"Topic {t} not in bag. Topics: {sorted(conns)}")
        # Pass 1: timestamps only, to match each photo with the nearest scan
        stamps = {t: [] for t in (a.image_topic, a.cloud_topic)}
        for c, ts, _ in reader.messages(connections=[conns[a.image_topic], conns[a.cloud_topic]]):
            stamps[c.topic].append(ts)
        img_t, cl_t = np.array(stamps[a.image_topic]), np.sort(stamps[a.cloud_topic])
        j = np.clip(np.searchsorted(cl_t, img_t), 1, len(cl_t) - 1)
        nearest = np.where(np.abs(cl_t[j - 1] - img_t) < np.abs(cl_t[j] - img_t), cl_t[j - 1], cl_t[j])
        good = np.abs(nearest - img_t) < a.max_gap * 1e9
        pairs = list(zip(img_t[good], nearest[good]))
        pick = [pairs[i] for i in np.unique(np.linspace(0, len(pairs) - 1, min(a.frames, len(pairs))).astype(int))]
        print(f"{len(img_t)} photos, {len(cl_t)} scans, {len(pairs)} matched within {a.max_gap * 1000:.0f} ms; "
              f"bag lasts {(img_t.max() - img_t.min()) / 1e9:.0f} s; using {len(pick)} frames")
        want_img, want_cl = {p[0] for p in pick}, {p[1] for p in pick}

        # Pass 2: read only the chosen messages, and write each frame as soon as its photo and scan are in
        a.out.parent.mkdir(parents=True, exist_ok=True)
        video = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (3 * PANEL_W, PANEL_H + 44))
        msgs, nxt, seconds, t_start = {}, 0, [], pick[0][0]
        for c, ts, raw in reader.messages(connections=[conns[a.image_topic], conns[a.cloud_topic]]):
            if (c.topic == a.image_topic and ts in want_img) or (c.topic == a.cloud_topic and ts in want_cl):
                msgs[(c.topic, ts)] = reader.deserialize(raw, c.msgtype)
            while nxt < len(pick) and (a.image_topic, pick[nxt][0]) in msgs and (a.cloud_topic, pick[nxt][1]) in msgs:
                ti, tc = pick[nxt]
                nxt += 1
                frame, s = render(msgs.pop((a.image_topic, ti)), msgs[(a.cloud_topic, tc)], K, dist, T, cfg,
                                  nxt, len(pick), (ti - t_start) / 1e9)
                seconds.append(s)
                video.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                if nxt == max(1, len(pick) // 2):
                    cv2.imwrite(str(a.out.with_suffix(".png")), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                if nxt == 1 or nxt % 10 == 0 or nxt == len(pick):
                    print(f"  {nxt}/{len(pick)}  {s:.2f} s/frame", flush=True)
                for key in [k for k in msgs if k[0] == a.cloud_topic and k[1] < tc]:
                    del msgs[key]
    video.release()
    if nxt < len(pick):
        print(f"Warning: only {nxt} of {len(pick)} frames written")
    info = {"bag": a.bag.name, "frames": nxt, "fps": a.fps, "video_seconds": round(nxt / a.fps, 1),
            "median_processing_s_per_frame": round(float(np.median(seconds[1:] or seconds)), 3)}
    a.out.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(f"Saved {a.out} and a still frame {a.out.with_suffix('.png')}: {info}")


if __name__ == "__main__":
    main()

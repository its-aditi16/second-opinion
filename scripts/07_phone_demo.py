"""Live demo with a phone camera: where is camera depth probably wrong? (camera only, no LiDAR)

The phone streams its camera over Wi-Fi (Android: the free "IP Webcam" app). The laptop takes the
newest photo, predicts depth, and runs the Milestone 4 model that uses no LiDAR. It uses the version
without "row in the image", because a hand-held phone has no fixed height or angle.

Honest limits, also shown on screen: the model was trained on off-road RELLIS-3D driving, so other
scenes are outside what it has seen; and on a laptop CPU each update takes a few seconds.

Usage (from the repo root, Windows):
    .venv\\Scripts\\python scripts\\07_phone_demo.py --url http://192.168.1.5:8080/shot.jpg   # IP Webcam
    .venv\\Scripts\\python scripts\\07_phone_demo.py --url http://192.168.1.5:4747/video      # DroidCam
    .venv\\Scripts\\python scripts\\07_phone_demo.py --camera 0                              # laptop webcam
    .venv\\Scripts\\python scripts\\07_phone_demo.py --image photo.jpg --out result.png      # one photo, no window
Keys in the window: s = save a snapshot to results/phone_demo/, q = quit.
"""
import argparse
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import joblib
import numpy as np

from secondopinion.camera_trust import predict_patches
from secondopinion.data import DATA, ROOT, load_config, load_image
from secondopinion.depth import predict_depth

MODEL_NAME = "gradient boosting, no row"
PANEL_W = 560
RED = np.array([236, 70, 71], np.float32)        # one hue: stronger red = more likely wrong


def fetch_snapshot(url: str) -> np.ndarray:
    """One JPEG from a phone snapshot URL (IP Webcam's /shot.jpg) as RGB."""
    with urllib.request.urlopen(url, timeout=10) as r:
        data = np.frombuffer(r.read(), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"No image from {url}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def latest_from_stream(cap: cv2.VideoCapture) -> np.ndarray:
    """Skip the frames that queued up while we were busy, and return the newest one as RGB."""
    for _ in range(5):
        cap.grab()
    ok, bgr = cap.read()
    if not ok:
        raise RuntimeError("Could not read from the camera stream")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def to_training_size(rgb: np.ndarray) -> np.ndarray:
    """Scale to 1920 pixels wide, like the RELLIS-3D photos, so a 40-pixel patch covers a similar share of the view."""
    s = 1920 / rgb.shape[1]
    return cv2.resize(rgb, (1920, int(round(rgb.shape[0] * s))), interpolation=cv2.INTER_AREA)


def overlay(rgb: np.ndarray, prob: np.ndarray, patch: int, threshold: float) -> np.ndarray:
    """Tint patches red where the model thinks camera depth is probably wrong."""
    H, W = prob.shape
    a = np.clip((prob - threshold) / (1 - threshold), 0, 1) * 0.65 + (prob >= threshold) * 0.15
    alpha = np.kron(a, np.ones((patch, patch)))[..., None]
    img = rgb[:H * patch, :W * patch].astype(np.float32)
    return (img * (1 - alpha) + RED * alpha).astype(np.uint8)


def depth_colour(depth: np.ndarray, vmax: float = 40) -> np.ndarray:
    d = np.clip(depth / vmax * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(d, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)


def panel(img: np.ndarray, title: str) -> np.ndarray:
    h = int(img.shape[0] * PANEL_W / img.shape[1])
    out = cv2.resize(img, (PANEL_W, h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(out, (0, 0), (PANEL_W, 28), (0, 0, 0), -1)
    cv2.putText(out, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def render(rgb: np.ndarray, model, inputs, cfg: dict, threshold: float) -> tuple[np.ndarray, float, float]:
    """One screen: camera | predicted depth | where camera depth may be wrong. Returns (RGB image, share flagged, seconds)."""
    t0 = time.perf_counter()
    rgb = to_training_size(rgb)
    depth = predict_depth(rgb, cfg["depth_model"])
    prob = predict_patches(rgb, depth, model, inputs, cfg["patch"])
    seconds = time.perf_counter() - t0
    flagged = float((prob >= threshold).mean())
    row = np.hstack([panel(rgb, "Phone camera"),
                     panel(depth_colour(depth), "Predicted depth (blue near, red far, 40 m)"),
                     panel(overlay(rgb, prob, cfg["patch"], threshold), f"Camera depth may be wrong ({flagged:.0%} of view)")])
    bar = np.zeros((34, row.shape[1], 3), np.uint8)
    note = (f"Camera only, no LiDAR. Model trained on off-road RELLIS-3D: other scenes are new to it. "
            f"{seconds:.1f} s per update. s = save, q = quit")
    cv2.putText(bar, note, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1, cv2.LINE_AA)
    return np.vstack([row, bar]), flagged, seconds


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="phone camera URL: IP Webcam .../shot.jpg, or a video stream URL")
    src.add_argument("--camera", type=int, help="a local camera index, e.g. 0 for the laptop webcam")
    src.add_argument("--image", type=Path, help="one photo, no window (for testing)")
    ap.add_argument("--threshold", type=float, default=0.5, help="flag patches with probability at least this")
    ap.add_argument("--out", type=Path, help="with --image: where to save the result")
    a = ap.parse_args()

    model_file = DATA / "models" / "camera_trust.joblib"
    if not model_file.exists():
        sys.exit(f"{model_file} not found. Run scripts/05_train_camera_trust.py first.")
    model, inputs = joblib.load(model_file)["models"][MODEL_NAME]
    print(f"Model: {MODEL_NAME}, inputs: {inputs}. Loading the depth model ...")

    if a.image:
        screen, flagged, s = render(load_image(a.image), model, inputs, cfg, a.threshold)
        out = a.out or ROOT / "results" / "phone_demo" / f"{a.image.stem}_demo.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), cv2.cvtColor(screen, cv2.COLOR_RGB2BGR))
        print(f"Saved {out}: {flagged:.0%} of patches flagged, {s:.1f} s")
        return

    snapshot = a.url and a.url.lower().split("?")[0].endswith((".jpg", ".jpeg"))
    cap = None if snapshot else cv2.VideoCapture(a.url if a.url else a.camera)
    if cap is not None:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            sys.exit(f"Could not open {a.url or a.camera}. Is the phone app running, on the same Wi-Fi?")
    save_dir = ROOT / "results" / "phone_demo"
    cv2.namedWindow("SecondOpinion phone demo", cv2.WINDOW_NORMAL)
    print("Running. In the window: s = save a snapshot, q = quit.")
    while True:
        try:
            rgb = fetch_snapshot(a.url) if snapshot else latest_from_stream(cap)
        except Exception as e:      # the phone went to sleep, Wi-Fi dropped, ...
            print(f"Camera problem: {e}. Retrying in 2 s.")
            time.sleep(2)
            continue
        screen, flagged, s = render(rgb, model, inputs, cfg, a.threshold)
        bgr = cv2.cvtColor(screen, cv2.COLOR_RGB2BGR)
        cv2.imshow("SecondOpinion phone demo", bgr)
        print(f"update: {s:.1f} s, {flagged:.0%} of patches flagged")
        key = cv2.waitKey(500) & 0xFF          # half a second to catch a key press
        if key == ord("q") or cv2.getWindowProperty("SecondOpinion phone demo", cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("s"):
            save_dir.mkdir(parents=True, exist_ok=True)
            path = save_dir / time.strftime("snapshot_%Y%m%d_%H%M%S.png")
            cv2.imwrite(str(path), bgr)
            print(f"Saved {path}")
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

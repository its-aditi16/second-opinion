"""SecondOpinion ROS 2 node.

Subscribes to a camera image and a LiDAR point cloud, matches them by time, builds the trust map
and publishes it as an image. Uses no terrain labels, so the water rule is off (see trust.live_trust_map).

Topics (change with ROS parameters):
    in:  /pylon_camera_node/image_raw   sensor_msgs/Image
         /os1_cloud_node/points         sensor_msgs/PointCloud2
    out: /secondopinion/trust_map       sensor_msgs/Image (rgb8)

Run (Ubuntu, after sourcing ROS 2 and the so_venv environment):
    python ros2/secondopinion_node/secondopinion_node/node.py
"""
import json
import os
import sys
import time
from pathlib import Path

# A LiDAR scan is about 6 MB. Fast DDS (the ROS 2 Jazzy default) does not deliver messages that
# large over its default transport, so use its large-data mode. The publisher needs it too.
os.environ.setdefault("FASTDDS_BUILTIN_TRANSPORTS", "LARGE_DATA")

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

import cv2
import numpy as np
import rclpy
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2

from secondopinion.data import load_config
from secondopinion.depth import predict_depth
from secondopinion.geometry import load_camera, load_lidar_to_cam, project
from secondopinion.trust import COLORS, NAMES, draw_trust, live_trust_map

# OpenCV names Bayer patterns from a different starting pixel than ROS, so rggb maps to BayerBG
# (checked by eye on the RELLIS-3D recording: the other choice swaps red and blue).
BAYER = {"bayer_rggb8": cv2.COLOR_BayerBG2RGB, "bayer_bggr8": cv2.COLOR_BayerRG2RGB,
         "bayer_gbrg8": cv2.COLOR_BayerGR2RGB, "bayer_grbg8": cv2.COLOR_BayerGB2RGB}


def image_to_rgb(msg: Image) -> np.ndarray:
    """sensor_msgs/Image -> RGB uint8 (H, W, 3)."""
    ch = {"rgb8": 3, "bgr8": 3, "mono8": 1}.get(msg.encoding, 1)
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
    a = a.reshape(msg.height, msg.width, ch) if ch == 3 else a.reshape(msg.height, msg.width)
    if msg.encoding == "rgb8":
        return a.copy()
    if msg.encoding == "bgr8":
        return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
    if msg.encoding in BAYER:
        return cv2.cvtColor(a, BAYER[msg.encoding])
    if msg.encoding == "mono8":
        return cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)
    raise ValueError(f"Unsupported image encoding: {msg.encoding}")


def cloud_to_xyz(msg: PointCloud2) -> np.ndarray:
    """sensor_msgs/PointCloud2 -> (N, 3) float64 x, y, z in the LiDAR frame."""
    p = point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)
    return np.column_stack([p["x"], p["y"], p["z"]]).astype(float)


def add_legend(rgb: np.ndarray, codes: np.ndarray, seconds: float) -> np.ndarray:
    out = rgb.copy()
    h = out.shape[0]
    cv2.rectangle(out, (0, 0), (460, 175), (0, 0, 0), -1)          # dark boxes so text reads on bright sky
    cv2.rectangle(out, (0, h - 60), (out.shape[1], h), (0, 0, 0), -1)
    for i, k in enumerate((1, 2, 3)):
        y = 50 + 45 * i
        cv2.rectangle(out, (20, y - 28), (50, y + 2), tuple(int(v * 255) for v in COLORS[k][:3]), -1)
        cv2.putText(out, f"{NAMES[k]} ({int((codes == k).sum())})", (62, y), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, f"water rule off: needs a terrain model | {seconds:.1f} s/frame", (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out


class SecondOpinionNode(Node):
    def __init__(self) -> None:
        super().__init__("secondopinion")
        calib = REPO / "data" / "calib" / "Rellis-3D" / "00000"
        self.declare_parameter("image_topic", "/pylon_camera_node/image_raw")
        self.declare_parameter("cloud_topic", "/os1_cloud_node/points")
        self.declare_parameter("camera_info", str(calib / "pylon_camera_info.yaml"))
        self.declare_parameter("transforms", str(calib / "transforms.yaml"))
        self.declare_parameter("max_time_difference", 0.05)   # seconds between matched image and scan
        self.declare_parameter("output_scale", 0.5)           # publish a smaller image
        self.declare_parameter("speed_file", str(REPO / "results" / "ros2_node_speed.json"))
        g = lambda n: self.get_parameter(n).value

        self.cfg = load_config()
        self.K, self.dist = load_camera(g("camera_info"))
        self.T = load_lidar_to_cam(g("transforms"))
        self.scale_out = float(g("output_scale"))
        self.speed_file = Path(g("speed_file"))
        self.times: list[dict] = []

        self.get_logger().info("Loading the depth model ...")
        predict_depth(np.zeros((1200, 1920, 3), np.uint8), self.cfg["depth_model"])   # load once, before any data
        # Best effort, as usual for sensor data: a busy node skips frames instead of slowing the publisher down
        qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.sync = ApproximateTimeSynchronizer(
            [Subscriber(self, Image, g("image_topic"), qos_profile=qos),
             Subscriber(self, PointCloud2, g("cloud_topic"), qos_profile=qos)],
            queue_size=5, slop=float(g("max_time_difference")))
        self.sync.registerCallback(self.on_pair)
        self.pub = self.create_publisher(Image, "/secondopinion/trust_map", 2)
        self.get_logger().info(f"Ready. Waiting for {g('image_topic')} + {g('cloud_topic')}")

    def on_pair(self, img: Image, cloud: PointCloud2) -> None:
        t0 = time.perf_counter()
        rgb, pts = image_to_rgb(img), cloud_to_xyz(cloud)
        h, w = rgb.shape[:2]
        uv, z, _ = project(pts, self.T, self.K, self.dist, w, h)
        t1 = time.perf_counter()
        cam = predict_depth(rgb, self.cfg["depth_model"])
        t2 = time.perf_counter()
        tm = live_trust_map(cam, uv, z, (h, w), self.cfg)
        total = time.perf_counter() - t0
        out = add_legend(draw_trust(rgb, tm["codes"], self.cfg["patch"]), tm["codes"], total)
        if self.scale_out != 1:
            out = cv2.resize(out, None, fx=self.scale_out, fy=self.scale_out, interpolation=cv2.INTER_AREA)
        msg = Image(header=img.header, height=out.shape[0], width=out.shape[1], encoding="rgb8",
                    is_bigendian=0, step=out.shape[1] * 3, data=out.tobytes())
        self.pub.publish(msg)

        dt = abs((img.header.stamp.sec + img.header.stamp.nanosec * 1e-9)
                 - (cloud.header.stamp.sec + cloud.header.stamp.nanosec * 1e-9))
        self.times.append({"total_s": total, "projection_s": t1 - t0, "depth_s": t2 - t1,
                           "trust_s": total - (t2 - t0), "pair_time_gap_s": dt})
        n = len(self.times)
        self.get_logger().info(f"frame {n}: {total:.2f} s (depth {t2 - t1:.2f} s), {len(z)} LiDAR points, "
                               f"scale x{tm['scale']:.2f}, image-scan gap {dt * 1000:.0f} ms")
        self.save_speed()   # after every frame, so stopping the node can never lose it

    def save_speed(self) -> None:
        """Write the average speed so far to results/ros2_node_speed.json."""
        if not self.times:
            return
        t = self.times[1:] or self.times   # the first frame includes loading the model
        mean = lambda k: float(np.mean([x[k] for x in t]))
        import torch
        report = {"frames_processed": len(self.times), "frames_in_average": len(t),
                  "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                  "torch_threads": torch.get_num_threads(),
                  "mean_total_s": round(mean("total_s"), 3), "mean_depth_s": round(mean("depth_s"), 3),
                  "mean_projection_s": round(mean("projection_s"), 3), "mean_trust_s": round(mean("trust_s"), 3),
                  "frames_per_second": round(1 / mean("total_s"), 3),
                  "mean_image_scan_gap_ms": round(1000 * mean("pair_time_gap_s"), 1)}
        self.speed_file.parent.mkdir(parents=True, exist_ok=True)
        self.speed_file.write_text(json.dumps(report, indent=2))


def main() -> None:
    rclpy.init()
    node = SecondOpinionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):   # Ctrl+C
        pass
    finally:
        print(f"Speed so far is in {node.speed_file}", flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

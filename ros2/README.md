# SecondOpinion ROS 2 node

Subscribes to the camera image and the LiDAR point cloud, matches them by time
(`message_filters.ApproximateTimeSynchronizer`), and publishes the trust map on
`/secondopinion/trust_map` (`sensor_msgs/Image`).

On a robot there are no terrain labels, so the node:
- fits the camera's scale on nearby LiDAR points in **smooth** patches instead of labelled firm ground
  (on the 300 evaluation frames: scale within 5% of the labelled version in 97% of frames, and a median
  99.2% of patch decisions match; worst frame 57.1%. See `no_labels_version` in `results/summary.json`);
- has **no water rule**: finding water needs a terrain model.

Tested with ROS 2 Jazzy on Ubuntu 24.04 (WSL2).

## Setup (once)

```bash
bash "/mnt/c/Users/ADITI CHAUHAN/OneDrive/Desktop/second opinion/ros2/install_ros2_jazzy.sh"
```

Convert the RELLIS-3D example recording (ROS 1) to ROS 2:

```bash
source ~/so_venv/bin/activate
cd ~/secondopinion_data/bags
unzip example_synced.bag.zip
rosbags-convert --src example_synced.bag --dst example_synced_ros2
```

## Run: three Ubuntu terminals

Every terminal first runs:

```bash
source /opt/ros/jazzy/setup.bash && source ~/so_venv/bin/activate
export FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA
cd "/mnt/c/Users/ADITI CHAUHAN/OneDrive/Desktop/second opinion"
```

`LARGE_DATA` matters: a LiDAR scan is about 6 MB, and with Fast DDS's default transport no scans
arrived at all (photos, at 2 MB, did). With it, scans arrive normally.

1. The node: `python ros2/secondopinion_node/secondopinion_node/node.py`
2. The recording: `ros2 bag play ~/secondopinion_data/bags/example_synced_ros2`
3. The viewer: `ros2 run rqt_image_view rqt_image_view /secondopinion/trust_map`

Stop the node with Ctrl+C. Its measured speed is in `results/ros2_node_speed.json`, updated after every frame.

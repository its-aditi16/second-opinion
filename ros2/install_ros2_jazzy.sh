#!/usr/bin/env bash
# Install ROS 2 Jazzy and the Python packages SecondOpinion needs, in WSL2 Ubuntu 24.04.
# Run once, in the Ubuntu terminal:
#   bash "/mnt/c/Users/ADITI CHAUHAN/OneDrive/Desktop/second opinion/ros2/install_ros2_jazzy.sh"
# It asks for your Ubuntu password. Takes about 15-30 minutes.
set -euo pipefail

echo "== 1/4 System packages"
sudo apt-get update
sudo apt-get install -y software-properties-common curl unzip python3-venv python3-pip
sudo add-apt-repository -y universe

echo "== 2/4 ROS 2 package source"
if ! dpkg -s ros2-apt-source >/dev/null 2>&1; then
  V=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F '"tag_name"' | awk -F'"' '{print $4}')
  CODENAME=$(. /etc/os-release && echo "$VERSION_CODENAME")
  curl -fL -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${V}/ros2-apt-source_${V}.${CODENAME}_all.deb"
  sudo dpkg -i /tmp/ros2-apt-source.deb
fi
sudo apt-get update

echo "== 3/4 ROS 2 Jazzy (base, bag tools, image viewer)"
sudo apt-get install -y ros-jazzy-ros-base ros-jazzy-message-filters ros-jazzy-rqt-image-view \
  ros-jazzy-rosbag2-storage-mcap python3-opencv

echo "== 4/4 Python environment for the node (~/so_venv)"
# --system-site-packages lets this environment see rclpy and the ROS message types.
python3 -m venv --system-site-packages ~/so_venv
~/so_venv/bin/pip install --upgrade pip
~/so_venv/bin/pip install "numpy<2" torch --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple
~/so_venv/bin/pip install "numpy<2" transformers pillow scipy pyyaml pandas scikit-learn rosbags

echo "== Check"
set +u
source /opt/ros/jazzy/setup.bash
set -u
~/so_venv/bin/python -c "import rclpy, message_filters, cv2, torch, transformers, rosbags, numpy; \
print('OK: rclpy, message_filters, cv2', cv2.__version__, 'torch', torch.__version__, 'numpy', numpy.__version__)"
echo "ROS 2 $(printenv ROS_DISTRO) is ready."

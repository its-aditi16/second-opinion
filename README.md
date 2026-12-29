# SecondOpinion

**When an off-road robot's camera and LiDAR disagree, or are both misleading, which one should it believe?**

SecondOpinion colours each part of the scene by how far the robot can trust what it sees:
green = trust both, blue = trust the LiDAR, orange = slow down, red = stay out.

> **Agreement is not safety.** Both sensors can report a puddle as flat ground, and it can still be deep.

*Status: Milestones 1, 2, 4 and 5 done. Every number below comes from a file in `results/`.*

## Results: 300 real frames from 5 RELLIS-3D recordings

60 frames per recording, spread evenly. Camera depth: Depth Anything V2 (metric outdoor, small).
Each frame counts once: the median inside each frame first, then across frames.

**Camera vs LiDAR difference by distance** (`results/by_distance.csv`)

| Distance | Frames | Before scale fix | After scale fix |
|---|---|---|---|
| 0–10 m | 300 | 27.8% | **6.0%** |
| 10–20 m | 299 | 18.8% | **15.8%** |
| 20–30 m | 297 | 22.5% | **34.9%** |
| 30+ m | 272 | 34.3% | **45.7%** |

One scale number per frame (median 0.80, `results/frames_used.csv`) fixes the camera near the robot,
but the difference still grows with distance.

**LiDAR scatter flags vegetation without any training** (`results/scatter_auc.csv`): AUC **0.885** over
300 frames (bushes and trees against firm and level ground). Per recording: 0.903, 0.901, 0.810, 0.899, 0.888.

**Agreement is not safety** (`results/by_terrain.csv`): the sensors agree best on puddles (5.0%) and mud (5.1%).
Puddles are still marked red.

Depth prediction: 0.15 s per image on a Tesla T4 in Colab (`results/depth_timing_t4.csv`).

## Predicting camera trouble without LiDAR

Many cheap robots have no LiDAR. A small model predicts, from the camera alone, which patches have
camera depth off by more than 15%. Inputs: predicted depth (before any scale fix), depth variation and
depth edges in the patch, brightness, contrast, texture, and the patch's row in the image. LiDAR and
terrain labels are never inputs; they only build the target and choose fair patches (firm or level
ground, smooth LiDAR, not water): 105,514 patches from 300 frames, 23.2% of them "wrong"
(`results/camera_trust_summary.json`).

Trained on four recordings and tested on the fifth, for each recording (`results/camera_trust_summary.csv`):

| Method | Mean AUC | Mean average precision | Recordings where AUC beats the rule |
|---|---|---|---|
| Simple rule: farther = wronger | 0.637 | 0.401 | – |
| Logistic regression | 0.707 | 0.497 | 5 of 5 |
| **Gradient boosting** | **0.829** | **0.587** | 5 of 5 |
| Gradient boosting without row | 0.748 | 0.465 | 5 of 5 |

![Camera trust per held-out recording](results/camera_trust.png)

**What it relies on** (`results/camera_trust_importance.csv`): the row in the image matters most
(shuffling it costs 0.25 AUC). The robot's camera is fixed, so for flat ground the row says roughly how
far away the ground should be, and the model flags depth that does not fit. That cue is specific to this
camera mounting, so the table also shows the model without it: image content alone still beats the
rule on AUC in every recording, though its average precision is lower than the rule's on recording 00000.

## Demo video

`results/demo.mp4`: 60 seconds of driving from the RELLIS-3D example recording, 300 frames,
with the photo, the trust map and the view from above side by side (`results/demo.json`).

![Demo frame](results/demo.png)

## ROS 2 node

`ros2/secondopinion_node/` subscribes to the camera and LiDAR topics, matches each photo to the scan
closest in time, and publishes the trust map as an image. See `ros2/README.md` to run it.

On a robot there are no terrain labels, so the node fits the camera's scale on smooth LiDAR patches
instead, and the water rule is off. On the 300 evaluation frames this matches the labelled version on
a median 99.2% of patch decisions (`no_labels_version` in `results/summary.json`).

Measured on the converted recording, laptop CPU (`results/ros2_node_speed.json`):

| Step | Seconds per frame |
|---|---|
| Depth prediction | 3.45 |
| Scatter and trust rules | 0.37 |
| LiDAR projection | 0.02 |
| **Total** | **3.83** (0.26 frames per second) |

Matched photo and scan were 24 ms apart on average. Depth prediction is 90% of the time; on a
Tesla T4 it took 0.15 s per image (above), so a GPU is what would make this run at sensor rate.

## How to run

Python 3.10 or newer.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows. On Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Fetch only the RELLIS-3D example frame (a few MB)
git clone --depth 1 --filter=blob:none --sparse https://github.com/unmannedlab/RELLIS-3D external/rellis
cd external/rellis && git sparse-checkout set utils && cd ../..

pytest                            # checks against values measured on the example frame
python scripts/01_one_frame.py    # writes results/one_frame/
```

The first run downloads Depth Anything V2 (about 100 MB) and predicts depth once. It runs on CPU, more slowly.
The depth map is cached in `data/depth/`.

### Many frames

```bash
python scripts/02_download.py --per-recording 5   # only the chosen frames, not the 25 GB archives
```

Check every picture in `results/alignment/` by eye: the LiDAR dots must follow the scene.

Depth prediction needs a GPU. Open `colab/predict_depth.ipynb` in Google Colab with a T4 GPU,
upload `data/colab_bundle.zip`, run the cells, and unzip the downloaded file into `data/depth/`. Then:

```bash
python scripts/04_evaluate.py                     # tables and charts in results/
```

## Credits and licences

- **Data:** [RELLIS-3D](https://github.com/unmannedlab/RELLIS-3D), Texas A&M University, CC BY-NC-SA 3.0 (non-commercial). The data is not included in this repository.
- **Depth model:** [Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf).
- **Water** comes from RELLIS-3D's hand-made terrain labels, not from a model.

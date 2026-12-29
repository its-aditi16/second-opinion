# SecondOpinion: project specification

**Question the project answers:** When an off-road robot's camera and LiDAR disagree, or are both misleading, which one should it believe?

**Owner:** Aditi Chauhan, final-year Computer Science student. This is a portfolio project for a computer vision and perception internship on off-road ground vehicles. She must be able to explain every part of it in an interview.

**One-line result to aim for:** "Built a camera-LiDAR trust map for off-road driving and evaluated it on [N] real frames from 5 recordings."

---

## 0. What we are building

### In simple words
SecondOpinion is software that looks at a scene through a robot's camera and its LiDAR, then colours the scene by how far the robot can trust what it sees. Green means trust both sensors, blue means trust the LiDAR, orange means slow down, and red means stay out.

It is like asking two witnesses what they saw. Sometimes they agree. Sometimes one is more reliable. Sometimes they agree and are both missing the danger. The software works out which case it is, for each part of the scene.

### The problem
Self-driving vehicles on city roads see lanes, kerbs and flat tarmac. Off-road vehicles on farms, mines and rough tracks see tall grass, bushes, mud and standing water, which confuse sensors:

- **Tall grass and bushes:** some laser beams hit leaves and others pass through, so the LiDAR can't give one clear distance.
- **Puddles:** both sensors can report flat ground, but neither knows how deep the water is.
- **Distance:** depth guessed from one photo can be wrong, especially in scale.

A robot that believes a sensor blindly may stop for harmless grass or drive into deep water. A robot that knows **when it could be wrong** can slow down instead.

### Who it is for
Teams building off-road ground vehicles for farming, mining, defence and research. In this project the "user" is an engineer who wants to see where perception can be trusted. No real robot is controlled.

### What goes in and what comes out

| Input | Output |
|---|---|
| One camera photo | A trust map drawn over the photo |
| One LiDAR scan taken at the same moment | The same map seen from above |
| The calibration linking the two sensors | A table of how far the sensors differ, by distance and terrain |
| Terrain labels from the dataset (used for water and for evaluation) | Charts and scores over many frames |

### A worked example
The example frame shows a muddy track with puddles, a person walking on the left, grass in the middle and bushes on the right.

| Part of the scene | What the sensors show | Decision |
|---|---|---|
| Grass track ahead | Smooth LiDAR, and the camera agrees | Green: trust both |
| A firm object where camera depth is far off | Smooth LiDAR, and the camera differs | Blue: trust LiDAR |
| Bushes on the right | LiDAR depth jumps around | Orange: slow down |
| Puddles in front | Both sensors say "flat ground" | Red: avoid, because agreement is not safety |

### What the finished project looks like
1. A command that takes one frame and saves the trust map and the view from above
2. An evaluation over up to 300 real frames, with tables and charts
3. A small model that predicts camera trouble without needing a LiDAR
4. A ROS 2 node that plays a recording and shows the trust map as it runs
5. A 60-second demo video and a clear README

### What makes it different
Many projects try to make a sensor more accurate. This one asks **when a sensor should not be believed**, and shows the answer in a way anyone can read. The most important output is honest doubt, not a perfect depth map.

### Words used in this document

| Word | Meaning |
|---|---|
| Frame | One photo and one LiDAR scan taken at almost the same moment |
| Recording | One continuous drive. The dataset has five |
| Depth | Distance straight ahead from the camera, in metres |
| Patch | A 40 x 40 pixel square of the photo. Each patch gets one decision |
| Scatter | How messy the LiDAR depth is inside a patch |
| Trust map | The photo coloured by decision |
| View from above | The same decisions on a top-down map, also called BEV |

---

## 1. How to work on this project

These rules are for Claude Code.

1. Build **one milestone at a time** (section 9). Stop after each one, show the output, and wait for Aditi.
2. After each milestone, explain in plain language what was built and why, then ask her two short questions an interviewer might ask.
3. Never invent a result. Every number in the README must come from a file in `results/` that the code produced.
4. Never replace real data or a real model with fake output outside `tests/`. If a download fails, stop and say so.
5. Reuse the verified code in section 7. Change it only if a test proves it wrong.
6. Keep it simple: plain functions, type hints, short docstrings, no unnecessary classes or frameworks.
7. Tasks marked **[ADITI]** are hers. Guide her, but don't do them for her.

---

## 2. Background

- **Camera:** sees colour and texture, but one photo can't give true distance. An AI model has to guess depth, and its scale is often wrong.
- **LiDAR:** measures distance with lasers, but beams pass through gaps in leaves and grass, so vegetation gives messy depth.
- **Water:** both sensors can see a puddle as flat ground. **Agreement is not safety.** This is the project's headline.

### What has already been found
Measured on one real RELLIS-3D frame (`000104`). One frame shows the idea works. It is not a final result.

| Terrain | Patches | Median LiDAR scatter |
|---|---|---|
| puddle | 165 | 0.0033 |
| mud | 12 | 0.0035 |
| grass | 176 | 0.0066 |
| person | 21 | 0.0102 |
| bush | 177 | 0.0403 |
| tree | 168 | 0.0839 |

- LiDAR scatter alone separates bushes and trees from other surfaces with an **AUC of 0.88**, with no training.
- At a scatter limit of 0.02, it flags 72% of bush and tree patches and wrongly flags 10% of the others.
- LiDAR returns normally from puddles in this frame, and they look flat. Do **not** assume that water makes LiDAR go silent.

---

## 3. Scope

**In scope**
- Project LiDAR onto camera images
- Predict depth from single images with a pretrained model
- Compare the sensors by distance and terrain
- Measure LiDAR reliability from scatter
- Produce a trust map, in the image and from above
- Evaluate on up to 300 frames
- Learn to predict where the camera is unreliable, without LiDAR
- Play it back as a ROS 2 node

**Out of scope**
- Training a depth model from scratch
- Training a terrain segmentation model (that is a separate project, Mitti)
- Path planning, robot control or live hardware

---

## 4. Data: RELLIS-3D

- **Code and example frame:** https://github.com/unmannedlab/RELLIS-3D
- **Full files:** https://huggingface.co/buckets/maskjp/RELLIS3D
- **Licence:** CC BY-NC-SA 3.0, non-commercial. Credit it in the README and don't commit the data.
- **Recordings:** `00000` to `00004`

### Example frame, for development and tests
In `utils/example/` of the RELLIS-3D repo:

| File | Contents |
|---|---|
| `frame000104-1581624663_149.jpg` | photo, 1920 x 1200 |
| `frame000104-1581624663_149.png` | terrain ID for every pixel, single channel |
| `000104.bin` | LiDAR scan: float32, N x 4 (x, y, z, intensity), 131,072 points |
| `000104.label` | terrain ID per LiDAR point: uint32, use `& 0xFFFF` |
| `pylon_camera_info.yaml` | camera matrix and 5 distortion values |
| `transforms.yaml` | camera pose relative to the LiDAR |

Fetch only what is needed:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/unmannedlab/RELLIS-3D external/rellis
cd external/rellis && git sparse-checkout set utils
```

### Full dataset files
Base URL: `https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/`

| File | Size |
|---|---|
| `Rellis_3D_pylon_camera_node.zip` | 11 GB |
| `Rellis_3D_pylon_camera_node_label_id.zip` | 94 MB |
| `Rellis_3D_os1_cloud_node_kitti_bin.zip` | 14 GB |
| `calibration/Rellis_3D_cam_intrinsic_20261222.zip` | 3 KB |
| `calibration/Rellis_3D_cam2lidar_20261222.zip` | 2 KB |

Try the `remotezip` package first, so only the chosen frames are downloaded. **This has not been tested against this server.** If it doesn't support partial downloads, stop and tell Aditi before downloading 25 GB.

Expected paths inside the archives, to be confirmed by listing them:

```
<seq>/pylon_camera_node/frame<number>-<timestamp>.jpg
<seq>/pylon_camera_node_label_id/frame<number>-<timestamp>.png
<seq>/os1_cloud_node_kitti_bin/<number>.bin
```

Match files on recording and frame number, and keep only frames that have all three.

### Terrain IDs

```
0 void      3 grass     4 tree      5 pole      6 water     7 sky
8 vehicle   9 object   10 asphalt  12 building 15 log      17 person
18 fence   19 bush     23 concrete 27 barrier  31 puddle   33 mud    34 rubble
```

| Group | IDs | Use |
|---|---|---|
| FIRM | 5, 8, 9, 10, 12, 15, 17, 18, 23, 27, 33, 34 | LiDAR is a fair judge of the camera |
| GROUND | 3, 10, 23, 31, 33 | roughly level, used to fit the camera's scale |
| PLANTS | 4, 19 | LiDAR is unreliable |
| WATER | 6, 31 | always avoid |

---

## 5. Depth models

Support both behind one function: `predict_depth(rgb) -> float32 array (H, W) in metres`.

### Default: Depth Anything V2, metric outdoor
- Hugging Face ID: `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf`
- Load with the `transformers` depth-estimation pipeline and read `predicted_depth`.
- It doesn't know the camera's focal length, so expect a scale error.

### Upgrade: Depth Anything 3, metric
- Code: https://github.com/ByteDance-Seed/Depth-Anything-3
- Model ID: `depth-anything/DA3METRIC-LARGE` (Apache 2.0)
- Its raw output is **not** in metres. Convert it with:

```
metres = output * focal / 300
focal  = average of fx and fy, scaled to the PROCESSED image size, not the original
```

At a processed width of 504 pixels, multiply the original focal length by `504 / 1920`. Using the original focal length makes every depth about 3.8 times too large.

### Where to run it
Depth prediction needs a GPU. Everything else runs on a normal laptop. Run prediction once, in Colab if needed, and save each depth map to `data/depth/<model>/<seq>_<frame>.npz`. All other scripts read those files.

---

## 6. Method

1. **Project.** Move LiDAR points into the camera's view and find their pixels, including lens distortion.
2. **Predict.** Get camera depth for the image.
3. **Fix the scale.** Per frame, take the median of `lidar / camera` over FIRM and GROUND points closer than 25 m. Need at least 50 points, otherwise skip the frame and log it. Report results **before and after** this step.
4. **Compare.** `difference = |camera - lidar| / lidar`. Group by distance (0-10, 10-20, 20-30, 30+ m) and by terrain.
5. **Measure LiDAR scatter.** In each 40 x 40 pixel patch with at least 6 points, fit a plane to `1 / depth`. The leftover error is the scatter. Flat surfaces fit almost perfectly, whatever their slope.
6. **Decide.** Apply these rules in order. Later rules override earlier ones.

| Code | Rule | Label | Colour |
|---|---|---|---|
| 0 | fewer than 6 LiDAR points | unknown | none |
| 1 | difference is 15% or less | trust both | green |
| 2 | difference is over 15% | trust LiDAR | blue |
| 3 | scatter is over 0.02 | slow down | orange |
| 4 | most of the patch is WATER | avoid | red |

The 15% and 0.02 limits are starting values. Keep them in `config.yaml`.

### Wording rules
- On PLANTS and WATER, say **"disagreement"**, not "camera error". LiDAR isn't reliable truth there.
- Water comes from the dataset's hand-made labels. State this clearly in the README.
- Near object edges, some LiDAR points hit the background. That is a known limit of the method.

---

## 7. Verified code

This was run on the example frame. Use it as `src/secondopinion/geometry.py` and `scatter.py`.

```python
import cv2, yaml, numpy as np
from scipy.spatial.transform import Rotation


def load_camera(path):
    c = yaml.safe_load(open(path))
    K = np.array(c["camera_matrix"]["data"], float).reshape(3, 3)
    dist = np.array(c["distortion_coefficients"]["data"], float)
    return K, dist


def load_lidar_to_cam(path):
    d = yaml.safe_load(open(path))["os1_cloud_node-pylon_camera_node"]
    q, t = d["q"], d["t"]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    T[:3, 3] = [t["x"], t["y"], t["z"]]
    return np.linalg.inv(T)  # the file stores camera->LiDAR; we need LiDAR->camera


def project(points, T, K, dist, w, h):
    """Return pixels (u, v), depth in metres, and the indices of points inside the image."""
    pc = points @ T[:3, :3].T + T[:3, 3]
    z = pc[:, 2]
    real = np.linalg.norm(points, axis=1) > 0.5  # (0,0,0) means the beam never came back
    # Cut to the camera's view first: lens distortion maths breaks far outside it
    x, y = pc[:, 0] / np.maximum(z, 1e-6), pc[:, 1] / np.maximum(z, 1e-6)
    near_view = real & (z > 0.5) & (np.abs(x) < 0.6 * w / K[0, 0]) & (np.abs(y) < 0.7 * h / K[1, 1])
    idx = np.where(near_view)[0]
    uv, _ = cv2.projectPoints(pc[idx].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
    uv = uv.reshape(-1, 2)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
    return uv[ok], z[idx][ok], idx[ok]


def lidar_scatter(uv, z, patch, w, h, min_pts=6):
    """Per patch: point count, median depth, and leftover error after fitting a plane to 1/depth."""
    H, W = h // patch, w // patch
    count, depth = np.zeros((H, W), int), np.full((H, W), np.nan)
    scatter = np.full((H, W), np.nan)
    r, c = (uv[:, 1] // patch).astype(int), (uv[:, 0] // patch).astype(int)
    for i in range(H):
        for j in range(W):
            m = (r == i) & (c == j)
            count[i, j] = m.sum()
            if count[i, j] < min_pts:
                continue
            A = np.c_[(uv[m] - uv[m].mean(0)) / patch, np.ones(m.sum())]
            inv = 1.0 / z[m]
            coef, *_ = np.linalg.lstsq(A, inv, rcond=None)
            left_over = np.abs(inv - A @ coef) / np.median(inv)
            depth[i, j], scatter[i, j] = np.median(z[m]), np.percentile(left_over, 80)
    return count, depth, scatter
```

### Mistakes to avoid
- **LiDAR axes:** for the view from above, use camera coordinates (`x` = right, `z` = forward). Plotting raw LiDAR `x` as forward gives an empty picture.
- **Calibration direction:** `transforms.yaml` must be inverted before use.
- **Calibration per recording:** each recording has its own files. Don't reuse one for all.
- **Empty beams:** about 40% of rows in a scan are `(0, 0, 0)`. Remove them.

---

## 8. Repo structure

```
second-opinion/
  README.md
  SPEC.md
  config.yaml              # limits, patch size, frames per recording, model name
  requirements.txt
  src/secondopinion/
    geometry.py            # calibration and projection
    scatter.py             # LiDAR reliability
    data.py                # find, download and load frames
    depth.py               # depth models and caching
    trust.py               # comparison and decision rules
    plots.py               # overlay, trust map, view from above, charts
  scripts/
    01_one_frame.py
    02_download.py
    03_predict_depth.py
    04_evaluate.py
    05_train_camera_trust.py
    06_make_video.py
  ros2/secondopinion_node/
  tests/
  results/                 # CSV tables and figures, committed
  data/                    # ignored by git
  external/                # ignored by git
```

Python 3.10 or newer. Main packages: numpy, scipy, opencv-python, pandas, pyarrow, matplotlib, scikit-learn, pyyaml, torch, transformers, remotezip, pytest.

---

## 9. Milestones

### Milestone 1: one frame
Build geometry, scatter, depth, trust rules and plots, and run them on the example frame.

**Done when:**
- `pytest` passes (section 10)
- The LiDAR dots follow the person and the ground in the overlay
- `results/one_frame/` has the overlay, trust map, view from above and comparison table
- **[ADITI]** She has noted two places where the trust map looks wrong, and why

### Milestone 2: up to 300 frames
Download frames spread evenly across all 5 recordings. Test with 5 per recording, then use up to 60.

**Done when:**
- An alignment picture has been checked by eye for **every recording**
- `results/by_distance.csv` and `results/by_terrain.csv` exist, before and after the scale fix
- The scatter AUC is reported overall **and per recording**
- Each frame counts once: take the median inside each frame first, then across frames. Ignore groups with fewer than 20 points in a frame
- Skipped frames are listed with the reason

**Apply for the internship once this milestone is done.**

### Milestone 3: compare depth models
Run Depth Anything V2 and 3 on the same frames.

**Done when:** one table compares both by distance and terrain, with speed per image and the GPU named.

### Milestone 4: predict camera trouble without LiDAR
Many cheap robots have no LiDAR. Train a small model to predict where camera depth is likely to be wrong, using only what the camera provides.

- **Unit:** one patch, FIRM and GROUND patches with low scatter only, excluding WATER, so LiDAR is a fair judge
- **Target:** is the difference over 15% after the scale fix?
- **Inputs:** predicted depth, local depth variation, depth edges, brightness, contrast, image texture, and row in the image
- **Never use** LiDAR values or hand-made terrain labels as inputs
- **Models:** logistic regression first, then gradient boosting
- **Split by recording:** train on four, test on the fifth, and repeat for all five. Splitting patches at random would leak near-identical frames
- **Compare against** a simple rule that uses predicted depth alone

**Done when:** AUC and average precision are reported per held-out recording, next to the simple rule. If the model doesn't beat the rule, report that honestly.

### Milestone 5: demo video and ROS 2
- A 60-second video: photo, trust map and view from above, side by side
- A ROS 2 node that subscribes to image and point cloud topics, matches them by time, and publishes the trust map as an image
- The RELLIS-3D recordings are ROS 1 bags, so convert them with the `rosbags` package. Start with the 2 GB synced example bag: `bags/examples/example_synced.bag.zip`

**Done when:** the node runs on the converted recording, and its average speed is measured and reported.

### If time is short
Milestones 1 and 2 are essential. Then do 5, because ROS is a required skill for the role. Do 4 next, and 3 last.

---

## 10. Tests

Use the example frame. These values are measured, so a mismatch means something is broken.

| Test | Expected |
|---|---|
| Points inside the image | 7,599 (allow ±20) |
| Nearest and farthest depth | 4.46 m and 49.39 m (allow ±0.05) |
| Image label matches LiDAR point label, ignoring void | about 0.79, must be above 0.75 |
| Scatter AUC, PLANTS against FIRM and GROUND, patch 40 | 0.88 (allow ±0.02) |
| Median scatter, puddle below bush | true |

Also test:
- A made-up flat, tilted surface gives scatter close to 0
- Random depths give high scatter
- Each decision rule produces the right code, and water overrides everything

---

## 11. README outline

1. Title, one-sentence pitch and the trust map image
2. The question, and "Agreement is not safety"
3. Demo video
4. Results table, with the number of frames and recordings
5. How it works, in five short steps
6. **Where it fails**, with pictures **[ADITI]**
7. How to run it
8. What is borrowed and what is new
9. Credits and licences

**Borrowed:** RELLIS-3D data, the Depth Anything models, and standard projection maths.
**This project's part:** the scatter measure as used here, the trust rules, the evaluation, and the camera-only predictor.

Don't claim to be first. Related work exists, including a 2026 paper on fusing LiDAR and camera by failure type for construction robots (arXiv 2610.05505). Link it.

---

## 12. Resume line

Fill this in only from files in `results/`:

> Built a camera-LiDAR trust map for off-road driving, evaluated on [N] frames from 5 recordings. LiDAR scatter flagged vegetation with [X] AUC, and camera depth differed from LiDAR by [Y]% within 10 m, rising to [Z]% beyond 20 m.

If the difference doesn't rise with distance, change the sentence to match what was found.

---

## 13. Questions Aditi should be able to answer

1. What is the difference between intrinsics and extrinsics?
2. Why does depth from one photo have the wrong scale?
3. Why fit a plane to `1 / depth` instead of depth?
4. Why isn't LiDAR always the truth?
5. Why does each frame count once?
6. Why split by recording and not at random?
7. What does an AUC of 0.88 mean?
8. How would this work on a robot with no terrain labels?

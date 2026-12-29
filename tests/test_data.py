"""Frame matching and selection, and the 'each frame counts once' summary. No downloads."""
import pandas as pd

from secondopinion.data import ARCHIVES, complete_frames, index_names, pick_evenly
from secondopinion.trust import per_frame_summary

NAMES = {
    "img": ["Rellis-3D/00000/pylon_camera_node/frame000001-1581624663_149.jpg",
            "Rellis-3D/00000/pylon_camera_node/frame000002-1581624663_249.jpg",
            "Rellis-3D/00001/pylon_camera_node/frame000007-1581624700_000.jpg",
            "Rellis-3D/00000/pylon_camera_node/"],
    "lab": ["Rellis-3D/00000/pylon_camera_node_label_id/frame000002-1581624663_249.png",
            "Rellis-3D/00001/pylon_camera_node_label_id/frame000007-1581624700_000.png"],
    "pts": ["Rellis-3D/00000/os1_cloud_node_kitti_bin/000001.bin",
            "Rellis-3D/00000/os1_cloud_node_kitti_bin/000002.bin",
            "Rellis-3D/00001/os1_cloud_node_kitti_bin/000007.bin"],
}


def test_only_frames_with_all_three_files_are_kept():
    tables = {k: index_names(NAMES[k], ARCHIVES[k][1]) for k in ARCHIVES}
    assert complete_frames(tables) == {"00000": [2], "00001": [7]}   # frame 1 has no label image


def test_pick_evenly_spans_first_to_last():
    assert pick_evenly(list(range(100)), 5) == [0, 25, 50, 74, 99]
    assert pick_evenly([3, 4], 5) == [3, 4]
    assert pick_evenly([], 5) == []


def test_each_frame_counts_once():
    """Frame A has 1000 points at 10%, frame B 20 points at 30%: the answer is the median of 10 and 30."""
    rows = [("00000", "A", "near", 10.0)] * 1000 + [("00000", "B", "near", 30.0)] * 20 \
        + [("00000", "C", "near", 99.0)] * 19                          # too few points: ignored
    d = pd.DataFrame(rows, columns=["seq", "frame", "distance", "diff_pct"])
    d["diff_pct_raw"] = d.diff_pct
    d["diff_m"] = d.diff_pct / 10
    t = per_frame_summary(d, "distance")
    assert t.loc["near", "frames"] == 2
    assert t.loc["near", "median_diff_pct"] == 20.0

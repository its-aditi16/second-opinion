"""Milestone 4: predict where camera depth is likely wrong, without LiDAR.

Needs data/patches.parquet (04_evaluate.py) and the cached depth maps.
Unit: one patch where LiDAR is a fair judge (FIRM or GROUND, low scatter, not WATER).
Target: camera vs LiDAR difference over disagree_limit after the scale fix.
Inputs: camera only (see camera_trust.FEATURES). Test: train on four recordings, test on the fifth.

Usage (from the repo root):
    python scripts/05_train_camera_trust.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance

from secondopinion import plots
from secondopinion.camera_trust import FEATURES, camera_features, fair_patches, leave_one_recording_out, models
from secondopinion.data import DATA, ROOT, load_config, load_frames, load_image
from secondopinion.depth import cache_path, load_depth

RESULTS = ROOT / "results"
FEATURES_FILE = DATA / "camera_features.parquet"


def build_table(cfg: dict) -> pd.DataFrame:
    """Camera inputs for every patch, joined to the LiDAR-based target. Cached in data/."""
    if FEATURES_FILE.exists():
        return pd.read_parquet(FEATURES_FILE)
    frames = load_frames().set_index(["seq", "frame"])
    patches = pd.read_parquet(DATA / "patches.parquet")
    rows = []
    for n, ((seq, frame), g) in enumerate(patches.groupby(["seq", "frame"]), 1):
        f = frames.loc[(seq, frame)]
        feats = camera_features(load_image(ROOT / f.img), load_depth(cache_path(cfg["depth_model"], seq, frame)), cfg["patch"])
        r, c = g.row.to_numpy(), g.col.to_numpy()
        rows.append(g.assign(**{k: v[r, c] for k, v in feats.items()}))
        if n % 50 == 0:
            print(f"  features: {n} frames")
    t = pd.concat(rows, ignore_index=True)
    t.to_parquet(FEATURES_FILE)
    return t


def main() -> None:
    cfg = load_config()
    t = build_table(cfg)
    data = t[fair_patches(t, cfg)].copy()
    data["wrong"] = (data.difference > cfg["disagree_limit"]).astype(int)
    print(f"{len(t)} patches, {len(data)} where LiDAR is a fair judge, from {data.groupby(['seq', 'frame']).ngroups} frames; "
          f"{data.wrong.mean():.1%} have camera depth off by more than {cfg['disagree_limit']:.0%}")

    cv = leave_one_recording_out(data)
    RESULTS.mkdir(exist_ok=True)
    cv.to_csv(RESULTS / "camera_trust_cv.csv", index=False)
    mean = cv.groupby("method", sort=False)[["auc", "average_precision"]].mean().round(4)
    rule = cv[cv.method.str.startswith("simple")].set_index("held_out")
    mean["recordings_where_auc_beats_rule"] = [
        int((cv[cv.method == m].set_index("held_out").auc > rule.auc).sum()) for m in mean.index]
    mean.to_csv(RESULTS / "camera_trust_summary.csv")

    # What gradient boosting relies on: AUC lost when one input is shuffled, on each held-out recording
    rows = []
    for seq in sorted(data.seq.unique()):
        tr, te = data[data.seq != seq], data[data.seq == seq].sample(n=min(5000, (data.seq == seq).sum()), random_state=0)
        gb = models()["gradient boosting"][0].fit(tr[FEATURES], tr.wrong)
        imp = permutation_importance(gb, te[FEATURES], te.wrong, scoring="roc_auc", n_repeats=3, random_state=0)
        rows.append(pd.Series(imp.importances_mean, index=FEATURES, name=seq))
    importance = pd.concat(rows, axis=1)
    importance["mean_auc_lost"] = importance.mean(axis=1)
    importance = importance.sort_values("mean_auc_lost", ascending=False).round(4)
    importance.to_csv(RESULTS / "camera_trust_importance.csv")

    # Fit on all five recordings: coefficients to explain, and a model for the phone demo
    final = models()
    for m, inputs in final.values():
        m.fit(data[inputs], data.wrong)
    lr = final["logistic regression"][0]
    coef = pd.Series(lr[-1].coef_[0], index=FEATURES).sort_values(key=abs, ascending=False).round(3)
    coef.rename("coefficient_per_std").to_csv(RESULTS / "camera_trust_logistic_coefficients.csv")
    (DATA / "models").mkdir(exist_ok=True)
    joblib.dump({"models": final, "patch": cfg["patch"]}, DATA / "models" / "camera_trust.joblib")   # name -> (model, inputs)

    plots.chart_camera_trust(cv, RESULTS / "camera_trust.png")
    summary = {"patches_total": int(len(t)), "patches_fair": int(len(data)), "share_wrong": round(float(data.wrong.mean()), 4),
               "frames": int(data.groupby(["seq", "frame"]).ngroups), "features": FEATURES,
               "mean_over_held_out_recordings": mean.to_dict(orient="index")}
    (RESULTS / "camera_trust_summary.json").write_text(json.dumps(summary, indent=2))

    pd.set_option("display.width", 160)
    print("\nPer held-out recording:\n", cv.to_string(index=False))
    print("\nMean over the 5 held-out recordings:\n", mean.to_string())
    print("\nLogistic regression, coefficient per standard deviation of each input:\n", coef.to_string())
    print("\nGradient boosting, AUC lost when one input is shuffled:\n", importance.mean_auc_lost.to_string())
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()

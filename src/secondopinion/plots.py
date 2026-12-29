"""Pictures: LiDAR overlay, camera depth, trust map and the view from above (BEV)."""
import matplotlib

matplotlib.use("Agg")  # save files, never open windows
import matplotlib.pyplot as plt
import numpy as np

from .trust import COLORS, NAMES


def lidar_overlay(image: np.ndarray, uv: np.ndarray, z: np.ndarray, path, vmax: float = 40,
                  title: str | None = None) -> None:
    """LiDAR dots on the photo, coloured by depth. They must follow the scene, or nothing else can be trusted."""
    plt.figure(figsize=(15, 9))
    plt.imshow(image)
    plt.scatter(uv[:, 0], uv[:, 1], c=z, s=5, cmap="turbo", vmax=vmax)
    plt.colorbar(label="LiDAR depth (m)", shrink=0.7)
    plt.axis("off")
    plt.title(title or f"LiDAR on camera: {len(z)} points")
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close()


def depth_image(depth: np.ndarray, path, title: str, vmax: float = 40) -> None:
    """A depth map as a colour picture."""
    plt.figure(figsize=(13, 8))
    plt.imshow(depth, cmap="turbo", vmax=vmax)
    plt.colorbar(label="depth (m)", shrink=0.7)
    plt.axis("off")
    plt.title(title)
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close()


def trust_overlay(image: np.ndarray, codes: np.ndarray, patch: int, path) -> None:
    """The photo coloured by decision, one colour per patch."""
    over = np.kron(COLORS[codes].transpose(2, 0, 1), np.ones((patch, patch))).transpose(1, 2, 0)
    plt.figure(figsize=(15, 9))
    plt.imshow(image[:over.shape[0], :over.shape[1]])
    plt.imshow(over)
    plt.axis("off")
    for k in range(1, 5):
        plt.scatter([], [], color=COLORS[k][:3], s=120, marker="s", label=f"{NAMES[k]} ({int((codes == k).sum())})")
    plt.legend(loc="upper left", fontsize=12)
    plt.title("SecondOpinion trust map (number of patches)")
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close()


BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def _style(ax) -> None:
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, length=0)
    ax.set_axisbelow(True)


def chart_by_distance(t, path, n_frames: int) -> None:
    """Median camera-LiDAR difference per distance band, before and after the scale fix."""
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.2, t.median_diff_pct_before_scale, 0.38, color=ORANGE, label="before scale fix")
    ax.bar(x + 0.2, t.median_diff_pct, 0.38, color=BLUE, label="after scale fix")
    for xi, v in zip(x + 0.2, t.median_diff_pct):
        ax.text(xi, v, f"{v:.0f}%", ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(x, [f"{i}\n({n} frames)" for i, n in zip(t.index, t.frames)])
    ax.set_ylabel("median difference (%)", color=INK2)
    ax.yaxis.grid(color=GRID)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"Camera vs LiDAR difference by distance ({n_frames} frames)", color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_by_terrain(t, path, n_frames: int) -> None:
    """Median difference per terrain after the scale fix. Hatched bars: LiDAR is not reliable truth there.

    Terrains seen in fewer than 1 in 5 frames (at most 5 frames) are left out as too rare.
    """
    min_frames = max(1, min(5, n_frames // 5))
    t = t[t.frames >= min_frames].sort_values("median_diff_pct")
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(t) + 1.6))
    y = np.arange(len(t))
    fair = t.lidar_fair_judge.astype(bool).to_numpy()
    ax.barh(y[fair], t.median_diff_pct[fair], 0.7, color=BLUE, label="camera vs LiDAR (LiDAR is a fair judge)")
    ax.barh(y[~fair], t.median_diff_pct[~fair], 0.7, color="white", edgecolor=BLUE, hatch="///",
            label="disagreement (plants, water, sky: LiDAR not reliable truth)")
    for yi, v in zip(y, t.median_diff_pct):
        ax.text(v, yi, f" {v:.0f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [f"{i} ({n})" for i, n in zip(t.index, t.frames)])
    ax.set_xlabel("median difference after scale fix (%)", color=INK2)
    ax.xaxis.grid(color=GRID)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title(f"By terrain ({n_frames} frames; frames per terrain in brackets)", color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_camera_trust(cv, path) -> None:
    """AUC and average precision per held-out recording: simple rule vs the two models."""
    methods = list(dict.fromkeys(cv.method))
    colors = [BLUE, ORANGE, "#00b894", "#f2a600"]          # categorical slots 1-4, fixed order
    seqs = sorted(cv.held_out.unique())
    x, wbar = np.arange(len(seqs)), 0.8 / len(methods)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, metric, title in [(axes[0], "auc", "AUC (0.5 = guessing)"),
                              (axes[1], "average_precision", "Average precision (dashes = guessing)")]:
        for i, (m, col) in enumerate(zip(methods, colors)):
            v = cv[cv.method == m].set_index("held_out").loc[seqs, metric]
            ax.bar(x + (i - (len(methods) - 1) / 2) * wbar, v, wbar * 0.92, color=col, label=m)
        if metric == "auc":
            ax.axhline(0.5, color=INK2, lw=1, ls="--")
            ax.set_ylim(0, 1)
        else:
            base = cv.drop_duplicates("held_out").set_index("held_out").loc[seqs, "share_wrong"]
            for xi, b in zip(x, base):
                ax.hlines(b, xi - 0.42, xi + 0.42, color=INK2, lw=1.2, ls="--")
            ax.set_ylim(0, 1)
        ax.set_xticks(x, [f"held out\n{s}" for s in seqs])
        ax.yaxis.grid(color=GRID)
        ax.set_title(title, color=INK, loc="left")
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(methods), frameon=False, fontsize=10)
    fig.suptitle("Predicting where camera depth is wrong, from the camera alone (train on 4 recordings, test on the 5th)",
                 color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def bev(points_cam: np.ndarray, uv: np.ndarray, codes: np.ndarray, patch: int, path, max_range: float = 40) -> None:
    """The same decisions seen from above. Uses camera coordinates: x = right, z = forward."""
    zone = codes[np.minimum(uv[:, 1] // patch, codes.shape[0] - 1).astype(int),
                 np.minimum(uv[:, 0] // patch, codes.shape[1] - 1).astype(int)]
    plt.figure(figsize=(8, 9))
    m = zone == 0
    plt.scatter(points_cam[m, 0], points_cam[m, 2], s=3, color="0.75", label=NAMES[0])
    for k in range(1, 5):
        m = zone == k
        plt.scatter(points_cam[m, 0], points_cam[m, 2], s=6, color=COLORS[k][:3], label=NAMES[k])
    plt.scatter(0, 0, marker="^", s=200, c="black", label="robot (camera)")
    plt.xlabel("left / right (m)")
    plt.ylabel("forward (m)")
    plt.axis("equal")
    plt.ylim(-2, max_range)
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.title("Trust map from above (BEV)")
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close()

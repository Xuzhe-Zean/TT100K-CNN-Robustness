import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# =========================================================
# 1. Paths and global settings
# =========================================================
ROOT = Path("../../runs_robustness_all_versions")
INPUT_JSON = ROOT / "all_robustness_results.json"
OUTPUT_DIR = ROOT / "paper_ready_all_backbones"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Choose metric: "accuracy", "recall_macro", "f1_macro"
METRIC_NAME = "accuracy"

BACKBONES = ["resnet18", "alexnet", "vgg16"]

BACKBONE_DISPLAY = {
    "resnet18": "ResNet18",
    "alexnet": "AlexNet",
    "vgg16": "VGG16",
}

METRIC_DISPLAY = {
    "accuracy": "Accuracy",
    "recall_macro": "Macro Recall",
    "f1_macro": "Macro F1",
}

# Representative optimised versions
REPRESENTATIVE_MODELS = {
    "resnet18": {
        "clean": "A_clean",
        "optimised": "D_high_noise_high_low_contrast",
    },
    "alexnet": {
        "clean": "A_clean",
        "optimised": "D_high_noise_high_low_contrast",
    },
    "vgg16": {
        "clean": "A_clean",
        "optimised": "D_low_noise_low_contrast",
    },
}


# =========================================================
# 2. Load saved results
# =========================================================
if not INPUT_JSON.exists():
    raise FileNotFoundError(f"Cannot find saved JSON:\n{INPUT_JSON.resolve()}")

with open(INPUT_JSON, "r", encoding="utf-8") as f:
    all_results = json.load(f)

print(f"Loaded saved results from: {INPUT_JSON.resolve()}")


# =========================================================
# 3. Helpers
# =========================================================
def get_model_key(backbone: str, version: str) -> str:
    return f"{backbone}_{version}"


def get_grid_key(metric_name: str) -> str:
    mapping = {
        "accuracy": "accuracy_grid",
        "recall_macro": "recall_macro_grid",
        "f1_macro": "f1_macro_grid",
    }
    if metric_name not in mapping:
        raise ValueError(f"Unsupported metric: {metric_name}")
    return mapping[metric_name]


def get_model_entry(backbone: str, mode: str):
    version = REPRESENTATIVE_MODELS[backbone][mode]
    model_key = get_model_key(backbone, version)

    if model_key not in all_results:
        raise KeyError(f"Model key not found in JSON: {model_key}")

    return model_key, all_results[model_key]


def get_metric_grid(backbone: str, mode: str, metric_name: str):
    model_key, entry = get_model_entry(backbone, mode)

    grid_key = get_grid_key(metric_name)
    if grid_key not in entry:
        raise KeyError(
            f"Cannot find '{grid_key}' in {model_key}. "
            f"Available keys: {list(entry.keys())}"
        )

    if "noise_levels" not in entry or "contrast_levels" not in entry:
        raise KeyError(
            f"Cannot find 'noise_levels' or 'contrast_levels' in {model_key}."
        )

    noise_levels = entry["noise_levels"]
    contrast_levels = entry["contrast_levels"]
    Z = np.array(entry[grid_key], dtype=float)

    expected_shape = (len(contrast_levels), len(noise_levels))
    if Z.shape != expected_shape:
        if Z.T.shape == expected_shape:
            Z = Z.T
        else:
            raise ValueError(
                f"Unexpected grid shape for {model_key}: {Z.shape}, "
                f"expected {expected_shape}."
            )

    return model_key, noise_levels, contrast_levels, Z


def make_display_title(backbone: str, mode: str) -> str:
    backbone_name = BACKBONE_DISPLAY[backbone]
    if mode == "clean":
        return f"{backbone_name} clean baseline"
    return f"{backbone_name} representative optimised model"


def choose_tick_positions(n: int, max_ticks: int = 5):
    if n <= max_ticks:
        return list(range(n))
    return np.linspace(0, n - 1, max_ticks, dtype=int).tolist()


def format_level(v: float) -> str:
    if abs(v - 1.0) < 1e-12:
        return "1.0"
    return f"{v:.4f}"


# =========================================================
# 4. Surface figure: 2 rows x 3 columns
# =========================================================
def plot_all_backbones_surfaces():
    fig = plt.figure(figsize=(21, 11.5))
    surf_for_colorbar = None

    panel_order = [
        ("resnet18", "clean"),
        ("alexnet", "clean"),
        ("vgg16", "clean"),
        ("resnet18", "optimised"),
        ("alexnet", "optimised"),
        ("vgg16", "optimised"),
    ]

    for idx, (backbone, mode) in enumerate(panel_order, start=1):
        _, noise_levels, contrast_levels, Z = get_metric_grid(backbone, mode, METRIC_NAME)

        X, Y = np.meshgrid(np.arange(len(noise_levels)), np.arange(len(contrast_levels)))

        ax = fig.add_subplot(2, 3, idx, projection="3d")

        surf = ax.plot_surface(
            X,
            Y,
            Z,
            cmap=cm.viridis,
            linewidth=0.25,
            edgecolor="gray",
            antialiased=True,
            vmin=0.0,
            vmax=1.0,
        )
        surf_for_colorbar = surf

        # Smaller panel titles than main title, but still readable
        ax.set_title(make_display_title(backbone, mode), fontsize=16, pad=14)

        # Increase x-axis label pad so it does not collide with tick labels
        ax.set_xlabel("Noise level", fontsize=13, labelpad=18)
        ax.set_ylabel("Contrast factor", fontsize=13, labelpad=10)
        ax.set_zlabel(METRIC_DISPLAY[METRIC_NAME], fontsize=13, labelpad=10)

        # Use fewer x ticks on the 3D surface figure to avoid crowding
        xt = choose_tick_positions(len(noise_levels), max_ticks=4)
        yt = choose_tick_positions(len(contrast_levels), max_ticks=5)

        ax.set_xticks(xt)
        ax.set_xticklabels(
            [format_level(noise_levels[i]) for i in xt],
            rotation=18,
            ha="right",
            fontsize=10
        )

        ax.set_yticks(yt)
        ax.set_yticklabels(
            [format_level(contrast_levels[i]) for i in yt],
            fontsize=11
        )

        ax.zaxis.set_major_locator(plt.MaxNLocator(5))
        ax.tick_params(axis="x", pad=1, labelsize=10)
        ax.tick_params(axis="y", pad=1, labelsize=11)
        ax.tick_params(axis="z", labelsize=11)

        ax.view_init(elev=28, azim=-58)

    fig.suptitle(
        f"Representative two-dimensional robustness surfaces across all three backbones ({METRIC_DISPLAY[METRIC_NAME]})",
        fontsize=22,
        y=0.98,
    )

    # Give a little more bottom space so the x labels breathe
    plt.subplots_adjust(
        left=0.03,
        right=0.88,
        top=0.91,
        bottom=0.07,
        wspace=0.08,
        hspace=0.18
    )

    cax = fig.add_axes([0.90, 0.18, 0.012, 0.60])
    cbar = fig.colorbar(surf_for_colorbar, cax=cax)
    cbar.ax.tick_params(labelsize=11)
    cbar.ax.set_title(METRIC_DISPLAY[METRIC_NAME], fontsize=14, pad=8)

    save_path = OUTPUT_DIR / f"all_backbones_surface_clean_vs_optimised_{METRIC_NAME}.png"
    plt.savefig(save_path, dpi=320, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved surface figure to: {save_path.resolve()}")


# =========================================================
# 5. Contour figure: 2 rows x 3 columns
# =========================================================
def plot_all_backbones_contours():
    fig, axes = plt.subplots(2, 3, figsize=(19.5, 10.5))
    axes = axes.flatten()

    contourf_for_colorbar = None

    panel_order = [
        ("resnet18", "clean"),
        ("alexnet", "clean"),
        ("vgg16", "clean"),
        ("resnet18", "optimised"),
        ("alexnet", "optimised"),
        ("vgg16", "optimised"),
    ]

    for ax, (backbone, mode) in zip(axes, panel_order):
        _, noise_levels, contrast_levels, Z = get_metric_grid(backbone, mode, METRIC_NAME)

        X, Y = np.meshgrid(noise_levels, contrast_levels)

        cf = ax.contourf(
            X,
            Y,
            Z,
            levels=14,
            cmap=cm.viridis,
            vmin=0.0,
            vmax=1.0
        )
        contourf_for_colorbar = cf

        c = ax.contour(
            X,
            Y,
            Z,
            levels=10,
            cmap=cm.viridis,
            linewidths=1.0
        )
        ax.clabel(c, inline=True, fontsize=10, fmt="%.2f")

        ax.set_title(make_display_title(backbone, mode), fontsize=16, pad=8)

        # Make "Noise level" and "Contrast factor" clearly larger
        ax.set_xlabel("Noise level", fontsize=15)
        ax.set_ylabel("Contrast factor", fontsize=15)

        ax.set_xscale("log")
        ax.set_yscale("log")

        xt = [noise_levels[i] for i in choose_tick_positions(len(noise_levels), max_ticks=5)]
        yt = [contrast_levels[i] for i in choose_tick_positions(len(contrast_levels), max_ticks=5)]

        ax.set_xticks(xt)
        ax.set_xticklabels(
            [format_level(v) for v in xt],
            rotation=22,
            ha="right",
            fontsize=12
        )

        ax.set_yticks(yt)
        ax.set_yticklabels(
            [format_level(v) for v in yt],
            fontsize=12
        )

        ax.tick_params(axis="x", labelsize=12)
        ax.tick_params(axis="y", labelsize=12)

    fig.suptitle(
        f"Representative contour maps across all three backbones ({METRIC_DISPLAY[METRIC_NAME]})",
        fontsize=22,
        y=0.98,
    )

    plt.subplots_adjust(
        left=0.06,
        right=0.88,
        top=0.91,
        bottom=0.09,
        wspace=0.22,
        hspace=0.30
    )

    cax = fig.add_axes([0.90, 0.16, 0.014, 0.66])
    cbar = fig.colorbar(contourf_for_colorbar, cax=cax)
    cbar.ax.tick_params(labelsize=11)
    cbar.ax.set_title(METRIC_DISPLAY[METRIC_NAME], fontsize=14, pad=8)

    save_path = OUTPUT_DIR / f"all_backbones_contour_clean_vs_optimised_{METRIC_NAME}.png"
    plt.savefig(save_path, dpi=320, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved contour figure to: {save_path.resolve()}")


# =========================================================
# 6. Main
# =========================================================
if __name__ == "__main__":
    plot_all_backbones_surfaces()
    plot_all_backbones_contours()
    print("Finished.")
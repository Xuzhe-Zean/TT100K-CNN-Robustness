import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# 1. Paths
# =========================================================
ROOT = Path("../../runs_robustness_all_versions")
INPUT_JSON = ROOT / "all_robustness_results.json"
OUTPUT_DIR = ROOT / "only_curves_from_existing_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# 2. Which versions to plot
# =========================================================
# 主四组：最适合正文
MAIN_FOUR_VERSIONS = [
    "A_clean",
    "B_low_noise",
    "C_low_contrast",
    "D_low_noise_low_contrast",
]

# 所有版本：如果你后面想画更完整的附录图，可以改成这个
ALL_VERSIONS = [
    "A_clean",
    "B_low_noise",
    "B_medium_noise",
    "B_high_noise",
    "C_low_contrast",
    "C_medium_low_contrast",
    "C_high_low_contrast",
    "D_low_noise_low_contrast",
    "D_medium_noise_medium_low_contrast",
    "D_high_noise_high_low_contrast",
]

# 这里先默认画主四组
VERSIONS_TO_PLOT = MAIN_FOUR_VERSIONS

BACKBONES = ["resnet18", "alexnet", "vgg16"]

BACKBONE_DISPLAY = {
    "resnet18": "ResNet18",
    "alexnet": "AlexNet",
    "vgg16": "VGG16",
}

VERSION_DISPLAY = {
    "A_clean": "A: Clean",
    "B_low_noise": "B: Low noise",
    "B_medium_noise": "B: Medium noise",
    "B_high_noise": "B: High noise",
    "C_low_contrast": "C: Low contrast",
    "C_medium_low_contrast": "C: Medium low contrast",
    "C_high_low_contrast": "C: High low contrast",
    "D_low_noise_low_contrast": "D: Low noise + low contrast",
    "D_medium_noise_medium_low_contrast": "D: Medium noise + medium low contrast",
    "D_high_noise_high_low_contrast": "D: High noise + high low contrast",
}

# =========================================================
# 3. Read existing results
# =========================================================
if not INPUT_JSON.exists():
    raise FileNotFoundError(f"Cannot find file: {INPUT_JSON.resolve()}")

with open(INPUT_JSON, "r", encoding="utf-8") as f:
    all_results = json.load(f)

print(f"Loaded results from: {INPUT_JSON.resolve()}")


# =========================================================
# 4. Helper
# =========================================================
def get_model_key(backbone, version):
    return f"{backbone}_{version}"


def collect_curve(backbone, version, kind="noise_only", metric="f1_macro"):
    model_key = get_model_key(backbone, version)
    if model_key not in all_results:
        return None, None

    result = all_results[model_key]

    if kind == "noise_only":
        x_labels = result["noise_only_curve"]["x_labels"]
        y = result["noise_only_curve"][metric]
    elif kind == "contrast_only":
        x_labels = result["contrast_only_curve"]["x_labels"]
        y = result["contrast_only_curve"][metric]
    else:
        raise ValueError("kind must be 'noise_only' or 'contrast_only'")

    return x_labels, y


# =========================================================
# 5. Plot 3-subplot figure
# =========================================================
def plot_three_backbone_subplots(kind="noise_only", metric="f1_macro", output_name="plot.png"):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), sharey=True)

    for ax, backbone in zip(axes, BACKBONES):
        plotted_any = False
        x_labels_ref = None

        for version in VERSIONS_TO_PLOT:
            x_labels, y = collect_curve(backbone, version, kind=kind, metric=metric)
            if x_labels is None:
                continue

            x = np.arange(len(x_labels))
            ax.plot(x, y, marker="o", linewidth=2, markersize=4, label=VERSION_DISPLAY[version])
            plotted_any = True
            x_labels_ref = x_labels

        ax.set_title(BACKBONE_DISPLAY[backbone], fontsize=12)
        ax.grid(True, linestyle="--", alpha=0.35)

        if x_labels_ref is not None:
            ax.set_xticks(np.arange(len(x_labels_ref)))

            # x轴文字太多，所以做旋转
            ax.set_xticklabels(x_labels_ref, rotation=30, fontsize=8)

        if kind == "noise_only":
            ax.set_xlabel("Noise level", fontsize=11)
        else:
            ax.set_xlabel("Contrast factor", fontsize=11)

        if not plotted_any:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                    ha="center", va="center", fontsize=12)

    axes[0].set_ylabel("Macro F1", fontsize=11)

    if kind == "noise_only":
        fig.suptitle("Noise-only Macro F1 curves for selected models", fontsize=14, y=1.03)
    else:
        fig.suptitle("Contrast-only Macro F1 curves for selected models", fontsize=14, y=1.03)

    # 图例放在整张图下方，并且给底部预留足够空间
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.01),
        frameon=False
    )

    # 给标题和底部图例都预留空间，避免遮挡横坐标
    plt.tight_layout(rect=[0.02, 0.16, 0.98, 0.95])

    plt.savefig(OUTPUT_DIR / output_name, dpi=280, bbox_inches="tight")
    plt.close()


# =========================================================
# 6. Also generate all-version figures if needed
# =========================================================
def plot_all_versions_set():
    global VERSIONS_TO_PLOT

    old_versions = VERSIONS_TO_PLOT

    # 主四组
    VERSIONS_TO_PLOT = MAIN_FOUR_VERSIONS
    plot_three_backbone_subplots(
        kind="noise_only",
        metric="f1_macro",
        output_name="main_four_noise_only_f1.png"
    )
    plot_three_backbone_subplots(
        kind="contrast_only",
        metric="f1_macro",
        output_name="main_four_contrast_only_f1.png"
    )

    # 所有版本
    VERSIONS_TO_PLOT = ALL_VERSIONS
    plot_three_backbone_subplots(
        kind="noise_only",
        metric="f1_macro",
        output_name="all_versions_noise_only_f1.png"
    )
    plot_three_backbone_subplots(
        kind="contrast_only",
        metric="f1_macro",
        output_name="all_versions_contrast_only_f1.png"
    )

    VERSIONS_TO_PLOT = old_versions


# =========================================================
# 7. Main
# =========================================================
if __name__ == "__main__":
    plot_all_versions_set()
    print(f"Finished. Saved figures to: {OUTPUT_DIR.resolve()}")
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# 1. Path settings
# =========================================================
ROOT = Path("../../runs_robustness_all_versions")
INPUT_CSV = ROOT / "clean_summary_table.csv"
OUTPUT_DIR = ROOT / "main_four_compare"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 主四组版本
TARGET_VERSIONS = [
    "A_clean",
    "B_low_noise",
    "C_low_contrast",
    "D_low_noise_low_contrast",
]

# 显示名称（论文图里更好看）
VERSION_DISPLAY = {
    "A_clean": "A: Clean",
    "B_low_noise": "B: Low noise",
    "C_low_contrast": "C: Low contrast",
    "D_low_noise_low_contrast": "D: Low noise + low contrast",
}

# backbone 顺序
BACKBONES = ["resnet18", "alexnet", "vgg16"]

# prettier display
BACKBONE_DISPLAY = {
    "resnet18": "ResNet18",
    "alexnet": "AlexNet",
    "vgg16": "VGG16",
}


# =========================================================
# 2. Read existing clean summary results
# =========================================================
def read_clean_summary(csv_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Cannot find file: {csv_path}")

    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "model_key": row["model_key"],
                "backbone": row["backbone"],
                "version": row["version"],
                "clean_accuracy": float(row["clean_accuracy"]),
                "clean_recall_macro": float(row["clean_recall_macro"]),
                "clean_f1_macro": float(row["clean_f1_macro"]),
            })
    return rows


# =========================================================
# 3. Filter main four regimes
# =========================================================
def filter_main_four(rows):
    filtered = [
        r for r in rows
        if r["version"] in TARGET_VERSIONS and r["backbone"] in BACKBONES
    ]
    return filtered


def build_metric_matrix(rows, metric_name):
    """
    return:
        matrix shape = [num_backbones, num_versions]
    """
    matrix = np.zeros((len(BACKBONES), len(TARGET_VERSIONS)), dtype=float)

    for i, backbone in enumerate(BACKBONES):
        for j, version in enumerate(TARGET_VERSIONS):
            matched = [
                r for r in rows
                if r["backbone"] == backbone and r["version"] == version
            ]
            if len(matched) == 0:
                raise ValueError(f"Missing result for {backbone} + {version}")
            matrix[i, j] = matched[0][metric_name]

    return matrix


# =========================================================
# 4. Plot grouped bar chart
# =========================================================
def plot_grouped_bar(metric_name, ylabel, output_name):
    rows = read_clean_summary(INPUT_CSV)
    rows = filter_main_four(rows)
    mat = build_metric_matrix(rows, metric_name)

    x = np.arange(len(BACKBONES))
    width = 0.18

    plt.figure(figsize=(11, 6.2))

    for j, version in enumerate(TARGET_VERSIONS):
        plt.bar(
            x + (j - 1.5) * width,
            mat[:, j],
            width=width,
            label=VERSION_DISPLAY[version]
        )

    plt.xticks(x, [BACKBONE_DISPLAY[b] for b in BACKBONES], fontsize=11)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(f"Clean-test comparison of the main four training regimes ({ylabel})", fontsize=13)
    plt.ylim(0, min(1.0, max(0.05, mat.max() + 0.08)))
    plt.grid(axis="y", linestyle="--", alpha=0.35)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / output_name, dpi=260)
    plt.close()


# =========================================================
# 5. Plot one clean Macro F1 figure for dissertation main text
# =========================================================
def plot_main_f1_figure():
    rows = read_clean_summary(INPUT_CSV)
    rows = filter_main_four(rows)
    mat = build_metric_matrix(rows, "clean_f1_macro")

    x = np.arange(len(BACKBONES))
    width = 0.18

    plt.figure(figsize=(11, 6.4))

    for j, version in enumerate(TARGET_VERSIONS):
        bars = plt.bar(
            x + (j - 1.5) * width,
            mat[:, j],
            width=width,
            label=VERSION_DISPLAY[version]
        )

        # 数值标注
        for bar in bars:
            h = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.008,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8
            )

    plt.xticks(x, [BACKBONE_DISPLAY[b] for b in BACKBONES], fontsize=11)
    plt.ylabel("Macro F1", fontsize=12)
    plt.title("Clean-test Macro F1 comparison of the main four training regimes", fontsize=13)
    plt.ylim(0, min(1.0, max(0.05, mat.max() + 0.12)))
    plt.grid(axis="y", linestyle="--", alpha=0.35)
    plt.legend(fontsize=10, loc="upper left")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "main_four_clean_f1_macro.png", dpi=300)
    plt.close()


# =========================================================
# 6. Save a small CSV table for the main four regimes
# =========================================================
def save_main_four_table():
    rows = read_clean_summary(INPUT_CSV)
    rows = filter_main_four(rows)

    out_csv = OUTPUT_DIR / "main_four_clean_summary_table.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "backbone", "version", "clean_accuracy", "clean_recall_macro", "clean_f1_macro"
        ])
        for backbone in BACKBONES:
            for version in TARGET_VERSIONS:
                matched = [
                    r for r in rows
                    if r["backbone"] == backbone and r["version"] == version
                ][0]
                writer.writerow([
                    backbone,
                    version,
                    f"{matched['clean_accuracy']:.6f}",
                    f"{matched['clean_recall_macro']:.6f}",
                    f"{matched['clean_f1_macro']:.6f}",
                ])


# =========================================================
# 7. Main
# =========================================================
def main():
    print(f"Reading existing results from: {INPUT_CSV.resolve()}")

    save_main_four_table()

    plot_grouped_bar(
        metric_name="clean_accuracy",
        ylabel="Accuracy",
        output_name="main_four_clean_accuracy.png"
    )

    plot_grouped_bar(
        metric_name="clean_recall_macro",
        ylabel="Macro Recall",
        output_name="main_four_clean_recall_macro.png"
    )

    plot_grouped_bar(
        metric_name="clean_f1_macro",
        ylabel="Macro F1",
        output_name="main_four_clean_f1_macro_grouped.png"
    )

    plot_main_f1_figure()

    print(f"Finished. Figures saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
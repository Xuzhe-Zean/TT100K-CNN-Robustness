import json
import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageFile

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, models
from torchvision.transforms import functional as TF

from sklearn.metrics import accuracy_score, recall_score, f1_score

# Optional: save interactive 3D html if plotly is installed
try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except Exception:
    PLOTLY_AVAILABLE = False

ImageFile.LOAD_TRUNCATED_IMAGES = True


# =========================================================
# 1. Main settings
# =========================================================
DATA_ROOT = Path("../../tt100k_classification_dataset")
TEST_ROOT = DATA_ROOT / "test"
OUTPUT_ROOT = Path("../../runs_robustness_all_versions")
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

BACKBONES = ["resnet18", "alexnet", "vgg16"]

VERSIONS = [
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

# Choose which models to evaluate
MODELS_TO_EVAL = [
    f"{backbone}_{version}"
    for backbone in BACKBONES
    for version in VERSIONS
]

IMAGE_SIZE = 96
BATCH_SIZE = 64
NUM_WORKERS = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

# Same normalization as your training code
MEAN = [0.5, 0.5, 0.5]
STD = [0.5, 0.5, 0.5]

# True = full grid, slower; False = quick test
USE_FULL_GRID = True

if USE_FULL_GRID:
    NOISE_LEVELS = [
        0.0001, 0.0002, 0.0003, 0.0006,
        0.0012, 0.0022, 0.0040, 0.0074,
        0.0136, 0.0251, 0.0464, 0.0858,
        0.1585, 0.2929, 0.5412, 1.0000,
    ]
    CONTRAST_LEVELS = [
        0.0100, 0.0127, 0.0162, 0.0207,
        0.0264, 0.0336, 0.0428, 0.0546,
        0.0695, 0.0886, 0.1129, 0.1438,
        0.1833, 0.2336, 0.2976, 0.3793,
        0.4833, 0.6158, 0.7848, 1.0000,
    ]
else:
    NOISE_LEVELS = [0.0001, 0.0012, 0.0136, 0.1585, 1.0000]
    CONTRAST_LEVELS = [0.0100, 0.0336, 0.1129, 0.3793, 1.0000]

# Surface metric shown in 3D/contour figures
SURFACE_METRIC = "accuracy"  # accuracy / recall_macro / f1_macro

# If True, matplotlib will pop up interactive 3D windows that you can rotate with the mouse
SHOW_INTERACTIVE_3D_WINDOWS = False
INTERACTIVE_3D_MODELS = []

# If plotly is available, save interactive html surfaces
SAVE_PLOTLY_HTML = True


# =========================================================
# 2. Utilities
# =========================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def save_json(obj, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def format_float_list(values):
    return [float(f"{v:.6f}") for v in values]


def choose_tick_positions(n, max_ticks=6):
    if n <= max_ticks:
        return list(range(n))
    idx = np.linspace(0, n - 1, max_ticks, dtype=int)
    return sorted(set(idx.tolist()))


def make_weight_path(backbone, version):
    """
    根据你前面所有训练脚本的命名规则自动生成权重路径
    """
    if version == "A_clean":
        return Path(f"runs_baseline_A/{backbone}_A_clean/weights/best_model.pth")

    if version == "B_low_noise":
        return Path(f"runs_baseline_B_low_noise/{backbone}_B_low_noise/weights/best_model.pth")

    if version == "B_medium_noise":
        return Path(f"runs_baseline_B_medium_noise/{backbone}_B_medium_noise/weights/best_model.pth")

    if version == "B_high_noise":
        return Path(f"runs_baseline_B_high_noise/{backbone}_B_high_noise/weights/best_model.pth")

    if version == "C_low_contrast":
        return Path(f"runs_baseline_B_contrast/{backbone}_B_contrast/weights/best_model.pth")

    if version == "C_medium_low_contrast":
        return Path(f"runs_baseline_B_medium_low_contrast/{backbone}_B_medium_low_contrast/weights/best_model.pth")

    if version == "C_high_low_contrast":
        return Path(f"runs_baseline_B_high_low_contrast/{backbone}_B_high_low_contrast/weights/best_model.pth")

    if version == "D_low_noise_low_contrast":
        return Path(f"runs_baseline_B_low_noise_contrast/{backbone}_B_low_noise_contrast/weights/best_model.pth")

    if version == "D_medium_noise_medium_low_contrast":
        return Path(f"runs_baseline_B_medium_noise_medium_low_contrast/{backbone}_B_medium_noise_medium_low_contrast/weights/best_model.pth")

    if version == "D_high_noise_high_low_contrast":
        return Path(f"runs_baseline_B_high_noise_high_low_contrast/{backbone}_B_high_noise_high_low_contrast/weights/best_model.pth")

    raise ValueError(f"Unknown version: {version}")


def build_model_specs():
    specs = {}
    for backbone in BACKBONES:
        for version in VERSIONS:
            key = f"{backbone}_{version}"
            specs[key] = {
                "arch": backbone,
                "weight_path": make_weight_path(backbone, version),
                "backbone": backbone,
                "version": version,
            }
    return specs


MODEL_SPECS = build_model_specs()


# =========================================================
# 3. Dataset with perturbation
# =========================================================
class RawImageFolderWithPaths(datasets.ImageFolder):
    def __getitem__(self, index):
        path, label = self.samples[index]
        img = self.loader(path)
        return img, label, path


def pil_add_gaussian_noise(img: Image.Image, std: float) -> Image.Image:
    arr = np.asarray(img).astype(np.float32) / 255.0
    noise = np.random.normal(0.0, std, size=arr.shape)
    arr = np.clip(arr + noise, 0.0, 1.0)
    arr = (arr * 255.0).astype(np.uint8)
    return Image.fromarray(arr)


class PerturbedTestDataset(Dataset):
    def __init__(self, root, image_size=96, noise_std=0.0, contrast_factor=1.0):
        self.base = RawImageFolderWithPaths(root)
        self.classes = self.base.classes
        self.class_to_idx = self.base.class_to_idx
        self.samples = self.base.samples

        self.image_size = image_size
        self.noise_std = float(noise_std)
        self.contrast_factor = float(contrast_factor)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        img, label, path = self.base[index]

        img = TF.resize(img, [self.image_size, self.image_size])

        if self.contrast_factor != 1.0:
            img = TF.adjust_contrast(img, self.contrast_factor)

        if self.noise_std > 0:
            img = pil_add_gaussian_noise(img, self.noise_std)

        img = TF.to_tensor(img)
        img = TF.normalize(img, mean=MEAN, std=STD)
        return img, label, path


def make_test_loader(test_root, image_size, batch_size, num_workers, noise_std=0.0, contrast_factor=1.0):
    dataset = PerturbedTestDataset(
        root=test_root,
        image_size=image_size,
        noise_std=noise_std,
        contrast_factor=contrast_factor,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return dataset, loader


# =========================================================
# 4. Model building/loading
# =========================================================
def get_num_classes():
    tmp = RawImageFolderWithPaths(TEST_ROOT)
    return len(tmp.classes), tmp.classes


def build_model(model_name: str, num_classes: int):
    model_name = model_name.lower()

    if model_name == "resnet18":
        try:
            model = models.resnet18(weights=None)
        except Exception:
            model = models.resnet18(pretrained=False)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif model_name == "alexnet":
        try:
            model = models.alexnet(weights=None)
        except Exception:
            model = models.alexnet(pretrained=False)
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, num_classes)

    elif model_name == "vgg16":
        try:
            model = models.vgg16(weights=None)
        except Exception:
            model = models.vgg16(pretrained=False)
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, num_classes)

    else:
        raise ValueError(f"Unsupported model name: {model_name}")

    return model


def safe_load_state_dict(model, weight_path: Path):
    ckpt = torch.load(weight_path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]

    new_ckpt = {}
    for k, v in ckpt.items():
        if k.startswith("module."):
            new_ckpt[k[len("module."):]] = v
        else:
            new_ckpt[k] = v

    model.load_state_dict(new_ckpt, strict=True)
    return model


# =========================================================
# 5. Evaluation
# =========================================================
@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    all_targets = []
    all_preds = []

    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)

        all_targets.extend(targets.cpu().numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())

    acc = accuracy_score(all_targets, all_preds)
    rec = recall_score(all_targets, all_preds, average="macro", zero_division=0)
    f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)

    return {
        "accuracy": float(acc),
        "recall_macro": float(rec),
        "f1_macro": float(f1),
    }


def evaluate_one_setting(model, noise_std, contrast_factor):
    _, loader = make_test_loader(
        test_root=TEST_ROOT,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        noise_std=noise_std,
        contrast_factor=contrast_factor,
    )
    return evaluate_model(model, loader, DEVICE)


def evaluate_grid_for_model(model_key, model):
    print(f"\n===== Evaluating {model_key} =====")

    clean_metrics = evaluate_one_setting(model, noise_std=0.0, contrast_factor=1.0)

    num_c = len(CONTRAST_LEVELS)
    num_n = len(NOISE_LEVELS)
    total = num_c * num_n

    acc_grid = np.zeros((num_c, num_n), dtype=np.float32)
    rec_grid = np.zeros((num_c, num_n), dtype=np.float32)
    f1_grid = np.zeros((num_c, num_n), dtype=np.float32)

    count = 0
    for ci, contrast in enumerate(CONTRAST_LEVELS):
        for ni, noise in enumerate(NOISE_LEVELS):
            metrics = evaluate_one_setting(model, noise_std=noise, contrast_factor=contrast)
            acc_grid[ci, ni] = metrics["accuracy"]
            rec_grid[ci, ni] = metrics["recall_macro"]
            f1_grid[ci, ni] = metrics["f1_macro"]

            count += 1
            print(
                f"[{model_key}] {count}/{total} | "
                f"contrast={contrast:.4f}, noise={noise:.4f} | "
                f"acc={metrics['accuracy']:.4f}, rec={metrics['recall_macro']:.4f}, f1={metrics['f1_macro']:.4f}"
            )

    # noise-only curves: contrast fixed at 1.0
    noise_curve = {
        "x_labels": ["clean"] + [f"{n:.4f}" for n in NOISE_LEVELS],
        "accuracy": [clean_metrics["accuracy"]],
        "recall_macro": [clean_metrics["recall_macro"]],
        "f1_macro": [clean_metrics["f1_macro"]],
    }
    for noise in NOISE_LEVELS:
        metrics = evaluate_one_setting(model, noise_std=noise, contrast_factor=1.0)
        noise_curve["accuracy"].append(metrics["accuracy"])
        noise_curve["recall_macro"].append(metrics["recall_macro"])
        noise_curve["f1_macro"].append(metrics["f1_macro"])

    # contrast-only curves: noise fixed at 0.0
    contrast_desc = sorted(CONTRAST_LEVELS, reverse=True)
    contrast_curve = {
        "x_labels": [f"{c:.4f}" for c in contrast_desc],
        "accuracy": [],
        "recall_macro": [],
        "f1_macro": [],
    }
    for contrast in contrast_desc:
        metrics = evaluate_one_setting(model, noise_std=0.0, contrast_factor=contrast)
        contrast_curve["accuracy"].append(metrics["accuracy"])
        contrast_curve["recall_macro"].append(metrics["recall_macro"])
        contrast_curve["f1_macro"].append(metrics["f1_macro"])

    result = {
        "model_key": model_key,
        "clean_metrics": clean_metrics,
        "noise_levels": format_float_list(NOISE_LEVELS),
        "contrast_levels": format_float_list(CONTRAST_LEVELS),
        "accuracy_grid": acc_grid.tolist(),
        "recall_macro_grid": rec_grid.tolist(),
        "f1_macro_grid": f1_grid.tolist(),
        "noise_only_curve": {
            "x_labels": noise_curve["x_labels"],
            "accuracy": format_float_list(noise_curve["accuracy"]),
            "recall_macro": format_float_list(noise_curve["recall_macro"]),
            "f1_macro": format_float_list(noise_curve["f1_macro"]),
        },
        "contrast_only_curve": {
            "x_labels": contrast_curve["x_labels"],
            "accuracy": format_float_list(contrast_curve["accuracy"]),
            "recall_macro": format_float_list(contrast_curve["recall_macro"]),
            "f1_macro": format_float_list(contrast_curve["f1_macro"]),
        },
    }
    return result


# =========================================================
# 6. Plotting: surface / contour / interactive 3D
# =========================================================
def get_metric_grid(result, metric_name):
    if metric_name == "accuracy":
        return np.array(result["accuracy_grid"], dtype=np.float32)
    if metric_name == "recall_macro":
        return np.array(result["recall_macro_grid"], dtype=np.float32)
    if metric_name == "f1_macro":
        return np.array(result["f1_macro_grid"], dtype=np.float32)
    raise ValueError("metric_name must be accuracy / recall_macro / f1_macro")


def plot_surface_and_contour_static(result, metric_name="accuracy"):
    model_key = result["model_key"]
    save_dir = OUTPUT_ROOT / model_key
    ensure_dir(save_dir)

    Z = get_metric_grid(result, metric_name)
    noise_levels = result["noise_levels"]
    contrast_levels = result["contrast_levels"]

    x = np.arange(len(noise_levels))
    y = np.arange(len(contrast_levels))
    X, Y = np.meshgrid(x, y)

    fig = plt.figure(figsize=(15, 6))

    # 3D surface
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    surf = ax1.plot_surface(X, Y, Z, cmap="viridis", edgecolor="k", linewidth=0.4, antialiased=True)
    fig.colorbar(surf, ax=ax1, shrink=0.7, pad=0.08)

    ax1.set_title(f"{model_key} - Surface ({metric_name})")
    ax1.set_xlabel("noise")
    ax1.set_ylabel("contrast")
    ax1.set_zlabel(metric_name)

    xt = choose_tick_positions(len(noise_levels), max_ticks=6)
    yt = choose_tick_positions(len(contrast_levels), max_ticks=6)
    ax1.set_xticks(xt)
    ax1.set_xticklabels([noise_levels[i] for i in xt], rotation=25, fontsize=8)
    ax1.set_yticks(yt)
    ax1.set_yticklabels([contrast_levels[i] for i in yt], fontsize=8)

    # contour
    ax2 = fig.add_subplot(1, 2, 2)
    contour = ax2.contour(X, Y, Z, levels=16, cmap="rainbow")
    ax2.clabel(contour, inline=True, fontsize=8, fmt="%.2f")
    ax2.set_title(f"{model_key} - Contour ({metric_name})")
    ax2.set_xlabel("noise")
    ax2.set_ylabel("contrast")

    ax2.set_xticks(xt)
    ax2.set_xticklabels([noise_levels[i] for i in xt], rotation=25, fontsize=8)
    ax2.set_yticks(yt)
    ax2.set_yticklabels([contrast_levels[i] for i in yt], fontsize=8)

    plt.tight_layout()
    plt.savefig(save_dir / f"{model_key}_{metric_name}_surface_contour.png", dpi=260)
    plt.close(fig)


def show_interactive_mpl_surface(result, metric_name="accuracy"):
    model_key = result["model_key"]
    Z = get_metric_grid(result, metric_name)
    noise_levels = result["noise_levels"]
    contrast_levels = result["contrast_levels"]

    x = np.arange(len(noise_levels))
    y = np.arange(len(contrast_levels))
    X, Y = np.meshgrid(x, y)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(X, Y, Z, cmap="viridis", edgecolor="k", linewidth=0.4, antialiased=True)
    fig.colorbar(surf, ax=ax, shrink=0.75, pad=0.1)

    ax.set_title(f"{model_key} - Interactive Surface ({metric_name})")
    ax.set_xlabel("noise")
    ax.set_ylabel("contrast")
    ax.set_zlabel(metric_name)

    xt = choose_tick_positions(len(noise_levels), max_ticks=6)
    yt = choose_tick_positions(len(contrast_levels), max_ticks=6)
    ax.set_xticks(xt)
    ax.set_xticklabels([noise_levels[i] for i in xt], rotation=25, fontsize=8)
    ax.set_yticks(yt)
    ax.set_yticklabels([contrast_levels[i] for i in yt], fontsize=8)

    plt.show()


def save_plotly_surface(result, metric_name="accuracy"):
    if not PLOTLY_AVAILABLE or not SAVE_PLOTLY_HTML:
        return

    model_key = result["model_key"]
    save_dir = OUTPUT_ROOT / model_key
    ensure_dir(save_dir)

    Z = get_metric_grid(result, metric_name)
    noise_levels = result["noise_levels"]
    contrast_levels = result["contrast_levels"]

    fig = go.Figure(data=[go.Surface(
        z=Z,
        x=noise_levels,
        y=contrast_levels,
        colorscale="Viridis"
    )])

    fig.update_layout(
        title=f"{model_key} - Interactive Surface ({metric_name})",
        scene=dict(
            xaxis_title="noise",
            yaxis_title="contrast",
            zaxis_title=metric_name,
        ),
        width=900,
        height=700,
    )

    fig.write_html(str(save_dir / f"{model_key}_{metric_name}_interactive_surface.html"))


# =========================================================
# 7. Group plots
# =========================================================
def plot_group_curve(group_name, model_keys, all_results, metric_name, kind, save_subdir):
    save_dir = OUTPUT_ROOT / save_subdir
    ensure_dir(save_dir)

    plt.figure(figsize=(12, 6))

    x_labels = None
    for model_key in model_keys:
        if model_key not in all_results:
            continue

        result = all_results[model_key]
        if kind == "noise_only":
            x_labels = result["noise_only_curve"]["x_labels"]
            y = result["noise_only_curve"][metric_name]
            xlabel = "noise level"
        elif kind == "contrast_only":
            x_labels = result["contrast_only_curve"]["x_labels"]
            y = result["contrast_only_curve"][metric_name]
            xlabel = "contrast factor"
        else:
            raise ValueError("kind must be noise_only or contrast_only")

        x = np.arange(len(x_labels))
        plt.plot(x, y, marker="o", label=model_key)

    if x_labels is None:
        plt.close()
        return

    plt.xticks(np.arange(len(x_labels)), x_labels, rotation=25)
    plt.xlabel(xlabel)
    plt.ylabel(metric_name)
    plt.title(f"{group_name} - {kind} - {metric_name}")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / f"{group_name}_{kind}_{metric_name}.png", dpi=240)
    plt.close()


def plot_clean_bar_group(group_name, model_keys, all_results, metric_name, save_subdir):
    save_dir = OUTPUT_ROOT / save_subdir
    ensure_dir(save_dir)

    valid_keys = [k for k in model_keys if k in all_results]
    if len(valid_keys) == 0:
        return

    y = [all_results[k]["clean_metrics"][metric_name] for k in valid_keys]
    x = np.arange(len(valid_keys))

    plt.figure(figsize=(12, 5.8))
    plt.bar(x, y)
    plt.xticks(x, valid_keys, rotation=25)
    plt.ylabel(metric_name)
    plt.title(f"{group_name} - Clean Test Comparison ({metric_name})")
    plt.tight_layout()
    plt.savefig(save_dir / f"{group_name}_clean_{metric_name}.png", dpi=240)
    plt.close()


# =========================================================
# 8. Summary tables
# =========================================================
def build_summary_table(all_results):
    rows = []
    for model_key, result in all_results.items():
        spec = MODEL_SPECS[model_key]
        rows.append({
            "model_key": model_key,
            "backbone": spec["backbone"],
            "version": spec["version"],
            "clean_accuracy": result["clean_metrics"]["accuracy"],
            "clean_recall_macro": result["clean_metrics"]["recall_macro"],
            "clean_f1_macro": result["clean_metrics"]["f1_macro"],
        })

    rows = sorted(rows, key=lambda x: (x["backbone"], x["version"]))
    return rows


def save_summary_csv(rows, path: Path):
    headers = [
        "model_key",
        "backbone",
        "version",
        "clean_accuracy",
        "clean_recall_macro",
        "clean_f1_macro",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(headers) + "\n")
        for row in rows:
            f.write(
                f"{row['model_key']},"
                f"{row['backbone']},"
                f"{row['version']},"
                f"{row['clean_accuracy']:.6f},"
                f"{row['clean_recall_macro']:.6f},"
                f"{row['clean_f1_macro']:.6f}\n"
            )


# =========================================================
# 9. Main
# =========================================================
def main():
    set_seed(SEED)
    print(f"Device: {DEVICE}")

    num_classes, class_names = get_num_classes()
    print(f"Num classes: {num_classes}")

    all_results = {}

    for model_key in MODELS_TO_EVAL:
        if model_key not in MODEL_SPECS:
            raise KeyError(f"{model_key} not found in MODEL_SPECS")

        arch = MODEL_SPECS[model_key]["arch"]
        weight_path = MODEL_SPECS[model_key]["weight_path"]

        if not weight_path.exists():
            print(f"[Skip] Weight not found: {weight_path}")
            continue

        model = build_model(arch, num_classes)
        model = safe_load_state_dict(model, weight_path)
        model = model.to(DEVICE)

        result = evaluate_grid_for_model(model_key, model)
        all_results[model_key] = result

        model_save_dir = OUTPUT_ROOT / model_key
        ensure_dir(model_save_dir)
        save_json(result, model_save_dir / f"{model_key}_robustness_results.json")

        # Static surface + contour
        for metric_name in ["accuracy", "recall_macro", "f1_macro"]:
            plot_surface_and_contour_static(result, metric_name)
            save_plotly_surface(result, metric_name)

        # Optional interactive matplotlib windows
        if SHOW_INTERACTIVE_3D_WINDOWS and model_key in INTERACTIVE_3D_MODELS:
            show_interactive_mpl_surface(result, SURFACE_METRIC)

    # Save all results together
    save_json(all_results, OUTPUT_ROOT / "all_robustness_results.json")

    # Save summary table
    summary_rows = build_summary_table(all_results)
    save_json(summary_rows, OUTPUT_ROOT / "clean_summary_table.json")
    save_summary_csv(summary_rows, OUTPUT_ROOT / "clean_summary_table.csv")

    # =====================================================
    # Overall comparisons
    # =====================================================
    for metric_name in ["accuracy", "recall_macro", "f1_macro"]:
        plot_clean_bar_group(
            group_name="all_models",
            model_keys=list(all_results.keys()),
            all_results=all_results,
            metric_name=metric_name,
            save_subdir="overall_compare"
        )

        plot_group_curve(
            group_name="all_models",
            model_keys=list(all_results.keys()),
            all_results=all_results,
            metric_name=metric_name,
            kind="noise_only",
            save_subdir="overall_compare"
        )

        plot_group_curve(
            group_name="all_models",
            model_keys=list(all_results.keys()),
            all_results=all_results,
            metric_name=metric_name,
            kind="contrast_only",
            save_subdir="overall_compare"
        )

    # =====================================================
    # Per-backbone comparisons
    # =====================================================
    for backbone in BACKBONES:
        model_keys = [f"{backbone}_{version}" for version in VERSIONS]

        for metric_name in ["accuracy", "recall_macro", "f1_macro"]:
            plot_clean_bar_group(
                group_name=backbone,
                model_keys=model_keys,
                all_results=all_results,
                metric_name=metric_name,
                save_subdir="per_backbone_compare"
            )

            plot_group_curve(
                group_name=backbone,
                model_keys=model_keys,
                all_results=all_results,
                metric_name=metric_name,
                kind="noise_only",
                save_subdir="per_backbone_compare"
            )

            plot_group_curve(
                group_name=backbone,
                model_keys=model_keys,
                all_results=all_results,
                metric_name=metric_name,
                kind="contrast_only",
                save_subdir="per_backbone_compare"
            )

    # =====================================================
    # Per-family comparisons
    # =====================================================
    family_groups = {
        "clean_family": ["A_clean"],
        "noise_family": ["B_low_noise", "B_medium_noise", "B_high_noise"],
        "contrast_family": ["C_low_contrast", "C_medium_low_contrast", "C_high_low_contrast"],
        "combined_family": [
            "D_low_noise_low_contrast",
            "D_medium_noise_medium_low_contrast",
            "D_high_noise_high_low_contrast"
        ],
    }

    for backbone in BACKBONES:
        for family_name, family_versions in family_groups.items():
            model_keys = [f"{backbone}_{version}" for version in family_versions]

            for metric_name in ["accuracy", "recall_macro", "f1_macro"]:
                plot_clean_bar_group(
                    group_name=f"{backbone}_{family_name}",
                    model_keys=model_keys,
                    all_results=all_results,
                    metric_name=metric_name,
                    save_subdir="per_family_compare"
                )

                plot_group_curve(
                    group_name=f"{backbone}_{family_name}",
                    model_keys=model_keys,
                    all_results=all_results,
                    metric_name=metric_name,
                    kind="noise_only",
                    save_subdir="per_family_compare"
                )

                plot_group_curve(
                    group_name=f"{backbone}_{family_name}",
                    model_keys=model_keys,
                    all_results=all_results,
                    metric_name=metric_name,
                    kind="contrast_only",
                    save_subdir="per_family_compare"
                )

    print("\nAll robustness evaluations and plots are finished.")
    print(f"Results saved to: {OUTPUT_ROOT.resolve()}")
    if PLOTLY_AVAILABLE and SAVE_PLOTLY_HTML:
        print("Interactive plotly HTML surfaces have also been saved.")
    else:
        print("Plotly not available or disabled; only static figures were saved.")


if __name__ == "__main__":
    main()
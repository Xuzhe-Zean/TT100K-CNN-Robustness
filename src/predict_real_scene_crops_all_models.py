import os
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# =========================
# 可修改参数
# =========================
BASE_DIR = Path(__file__).resolve().parent

CROP_DIR = BASE_DIR / "DAY_Light_test" / "crops" / "resized_96"
OUTPUT_CSV = BASE_DIR / "DAY_Light_test" / "real_scene_predictions_all_models.csv"

IMAGE_SIZE = 96
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MEAN = [0.5, 0.5, 0.5]
STD = [0.5, 0.5, 0.5]


# =========================
# 1. 模型路径配置
# =========================
MODEL_SPECS = {
    # ===== ResNet18 =====
    "resnet18_A_clean": {
        "arch": "resnet18",
        "weight_path": BASE_DIR / "runs_baseline_A" / "resnet18_A_clean" / "weights" / "best_model.pth",
    },
    "resnet18_B_low_noise": {
        "arch": "resnet18",
        "weight_path": BASE_DIR / "runs_baseline_B_low_noise" / "resnet18_B_low_noise" / "weights" / "best_model.pth",
    },
    "resnet18_B_medium_noise": {
        "arch": "resnet18",
        "weight_path": BASE_DIR / "runs_baseline_B_medium_noise" / "resnet18_B_medium_noise" / "weights" / "best_model.pth",
    },
    "resnet18_B_high_noise": {
        "arch": "resnet18",
        "weight_path": BASE_DIR / "runs_baseline_B_high_noise" / "resnet18_B_high_noise" / "weights" / "best_model.pth",
    },
    "resnet18_C_low_contrast": {
        "arch": "resnet18",
        "weight_path": BASE_DIR / "runs_baseline_B_contrast" / "resnet18_B_contrast" / "weights" / "best_model.pth",
    },
    "resnet18_C_medium_low_contrast": {
        "arch": "resnet18",
        "weight_path": BASE_DIR / "runs_baseline_B_medium_low_contrast" / "resnet18_B_medium_low_contrast" / "weights" / "best_model.pth",
    },
    "resnet18_C_high_low_contrast": {
        "arch": "resnet18",
        "weight_path": BASE_DIR / "runs_baseline_B_high_low_contrast" / "resnet18_B_high_low_contrast" / "weights" / "best_model.pth",
    },
    "resnet18_D_low_noise_low_contrast": {
        "arch": "resnet18",
        "weight_path": BASE_DIR / "runs_baseline_B_low_noise_contrast" / "resnet18_B_low_noise_contrast" / "weights" / "best_model.pth",
    },
    "resnet18_D_medium_noise_medium_low_contrast": {
        "arch": "resnet18",
        "weight_path": BASE_DIR / "runs_baseline_B_medium_noise_medium_low_contrast" / "resnet18_B_medium_noise_medium_low_contrast" / "weights" / "best_model.pth",
    },
    "resnet18_D_high_noise_high_low_contrast": {
        "arch": "resnet18",
        "weight_path": BASE_DIR / "runs_baseline_B_high_noise_high_low_contrast" / "resnet18_B_high_noise_high_low_contrast" / "weights" / "best_model.pth",
    },

    # ===== AlexNet =====
    "alexnet_A_clean": {
        "arch": "alexnet",
        "weight_path": BASE_DIR / "runs_baseline_A" / "alexnet_A_clean" / "weights" / "best_model.pth",
    },
    "alexnet_B_low_noise": {
        "arch": "alexnet",
        "weight_path": BASE_DIR / "runs_baseline_B_low_noise" / "alexnet_B_low_noise" / "weights" / "best_model.pth",
    },
    "alexnet_B_medium_noise": {
        "arch": "alexnet",
        "weight_path": BASE_DIR / "runs_baseline_B_medium_noise" / "alexnet_B_medium_noise" / "weights" / "best_model.pth",
    },
    "alexnet_B_high_noise": {
        "arch": "alexnet",
        "weight_path": BASE_DIR / "runs_baseline_B_high_noise" / "alexnet_B_high_noise" / "weights" / "best_model.pth",
    },
    "alexnet_C_low_contrast": {
        "arch": "alexnet",
        "weight_path": BASE_DIR / "runs_baseline_B_contrast" / "alexnet_B_contrast" / "weights" / "best_model.pth",
    },
    "alexnet_C_medium_low_contrast": {
        "arch": "alexnet",
        "weight_path": BASE_DIR / "runs_baseline_B_medium_low_contrast" / "alexnet_B_medium_low_contrast" / "weights" / "best_model.pth",
    },
    "alexnet_C_high_low_contrast": {
        "arch": "alexnet",
        "weight_path": BASE_DIR / "runs_baseline_B_high_low_contrast" / "alexnet_B_high_low_contrast" / "weights" / "best_model.pth",
    },
    "alexnet_D_low_noise_low_contrast": {
        "arch": "alexnet",
        "weight_path": BASE_DIR / "runs_baseline_B_low_noise_contrast" / "alexnet_B_low_noise_contrast" / "weights" / "best_model.pth",
    },
    "alexnet_D_medium_noise_medium_low_contrast": {
        "arch": "alexnet",
        "weight_path": BASE_DIR / "runs_baseline_B_medium_noise_medium_low_contrast" / "alexnet_B_medium_noise_medium_low_contrast" / "weights" / "best_model.pth",
    },
    "alexnet_D_high_noise_high_low_contrast": {
        "arch": "alexnet",
        "weight_path": BASE_DIR / "runs_baseline_B_high_noise_high_low_contrast" / "alexnet_B_high_noise_high_low_contrast" / "weights" / "best_model.pth",
    },

    # ===== VGG16 =====
    "vgg16_A_clean": {
        "arch": "vgg16",
        "weight_path": BASE_DIR / "runs_baseline_A" / "vgg16_A_clean" / "weights" / "best_model.pth",
    },
    "vgg16_B_low_noise": {
        "arch": "vgg16",
        "weight_path": BASE_DIR / "runs_baseline_B_low_noise" / "vgg16_B_low_noise" / "weights" / "best_model.pth",
    },
    "vgg16_B_medium_noise": {
        "arch": "vgg16",
        "weight_path": BASE_DIR / "runs_baseline_B_medium_noise" / "vgg16_B_medium_noise" / "weights" / "best_model.pth",
    },
    "vgg16_B_high_noise": {
        "arch": "vgg16",
        "weight_path": BASE_DIR / "runs_baseline_B_high_noise" / "vgg16_B_high_noise" / "weights" / "best_model.pth",
    },
    "vgg16_C_low_contrast": {
        "arch": "vgg16",
        "weight_path": BASE_DIR / "runs_baseline_B_contrast" / "vgg16_B_contrast" / "weights" / "best_model.pth",
    },
    "vgg16_C_medium_low_contrast": {
        "arch": "vgg16",
        "weight_path": BASE_DIR / "runs_baseline_B_medium_low_contrast" / "vgg16_B_medium_low_contrast" / "weights" / "best_model.pth",
    },
    "vgg16_C_high_low_contrast": {
        "arch": "vgg16",
        "weight_path": BASE_DIR / "runs_baseline_B_high_low_contrast" / "vgg16_B_high_low_contrast" / "weights" / "best_model.pth",
    },
    "vgg16_D_low_noise_low_contrast": {
        "arch": "vgg16",
        "weight_path": BASE_DIR / "runs_baseline_B_low_noise_contrast" / "vgg16_B_low_noise_contrast" / "weights" / "best_model.pth",
    },
    "vgg16_D_medium_noise_medium_low_contrast": {
        "arch": "vgg16",
        "weight_path": BASE_DIR / "runs_baseline_B_medium_noise_medium_low_contrast" / "vgg16_B_medium_noise_medium_low_contrast" / "weights" / "best_model.pth",
    },
    "vgg16_D_high_noise_high_low_contrast": {
        "arch": "vgg16",
        "weight_path": BASE_DIR / "runs_baseline_B_high_noise_high_low_contrast" / "vgg16_B_high_noise_high_low_contrast" / "weights" / "best_model.pth",
    },
}


# =========================
# 2. 类别名称读取
# =========================
def load_class_names():
    class_file = BASE_DIR / "runs_baseline_A" / "resnet18_A_clean" / "class_names.txt"
    if not class_file.exists():
        raise FileNotFoundError(f"找不到类别文件: {class_file}")

    with open(class_file, "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f if line.strip()]

    return class_names


# =========================
# 3. 构建模型
# =========================
def build_model(model_name: str, num_classes: int):
    model_name = model_name.lower()

    if model_name == "resnet18":
        try:
            model = models.resnet18(weights=None)
        except Exception:
            model = models.resnet18(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == "alexnet":
        try:
            model = models.alexnet(weights=None)
        except Exception:
            model = models.alexnet(pretrained=False)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)

    elif model_name == "vgg16":
        try:
            model = models.vgg16(weights=None)
        except Exception:
            model = models.vgg16(pretrained=False)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)

    else:
        raise ValueError(f"不支持的模型结构: {model_name}")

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


# =========================
# 4. 预处理
# =========================
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])


# =========================
# 5. 单张图片预测
# =========================
@torch.no_grad()
def predict_one_image(model, image_path: Path, class_names):
    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(DEVICE)

    model.eval()
    logits = model(x)
    probs = torch.softmax(logits, dim=1)[0]

    conf, pred_idx = torch.max(probs, dim=0)

    return int(pred_idx.item()), class_names[pred_idx.item()], float(conf.item())


# =========================
# 6. 主流程
# =========================
def main():
    if not CROP_DIR.exists():
        raise FileNotFoundError(f"找不到 crop 文件夹: {CROP_DIR}")

    class_names = load_class_names()
    num_classes = len(class_names)

    image_paths = sorted([
        p for p in CROP_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ])

    if len(image_paths) == 0:
        raise RuntimeError(f"{CROP_DIR} 里没有图片")

    print(f"共找到 {len(image_paths)} 张 crop 图片")
    print(f"设备: {DEVICE}")

    rows = []

    for model_key, spec in MODEL_SPECS.items():
        arch = spec["arch"]
        weight_path = spec["weight_path"]

        if not weight_path.exists():
            print(f"[跳过] 权重不存在: {weight_path}")
            continue

        print(f"\n正在加载模型: {model_key}")

        model = build_model(arch, num_classes)
        model = safe_load_state_dict(model, weight_path)
        model = model.to(DEVICE)

        for img_path in image_paths:
            pred_idx, pred_name, conf = predict_one_image(model, img_path, class_names)

            rows.append([
                img_path.name,
                model_key,
                arch,
                pred_idx,
                pred_name,
                conf
            ])

            print(f"  {img_path.name:20s} -> {pred_name:20s} ({conf:.4f})")

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "image_name",
            "model_key",
            "arch",
            "pred_index",
            "pred_class",
            "confidence"
        ])
        writer.writerows(rows)

    print("\n全部完成。")
    print(f"结果已保存到: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()